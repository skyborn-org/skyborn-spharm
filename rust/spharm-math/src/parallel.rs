//! Centralized type-erased Rayon worker dispatcher and lock-free range helpers.
//!
//! All production parallel loops across `spharm-math` and `spharm-core` route through the
//! `#[inline(never)]` entry points in this module instead of instantiating `rayon::iter::*`
//! iterator combinator trees per closure/element type. This eliminates Rayon monomorphization
//! bloat while keeping worker scratch strictly `O(n_workers)` and lock-free via atomic chunk
//! claiming. All `unsafe` disjoint-slice plumbing is isolated inside this single module.

use std::cell::UnsafeCell;
use std::collections::BTreeMap;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// Return the active Rayon thread pool size (always at least `1`).
#[inline(never)]
pub fn active_threads() -> usize {
    rayon::current_num_threads().max(1)
}

/// Upper bound on distinct cached pool thread counts (logical CPU count, at least global pool size).
#[inline]
pub fn max_pool_threads() -> usize {
    let logical = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    logical.max(active_threads()).max(1)
}

fn pool_cache() -> &'static RwLock<BTreeMap<usize, Arc<rayon::ThreadPool>>> {
    static CACHE: OnceLock<RwLock<BTreeMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(BTreeMap::new()))
}

fn get_or_create_pool(num_threads: usize) -> Result<Arc<rayon::ThreadPool>, String> {
    let target = num_threads.min(max_pool_threads()).max(1);
    {
        let guard = pool_cache()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pool) = guard.get(&target) {
            return Ok(Arc::clone(pool));
        }
    }
    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(target)
        .thread_name(move |idx| format!("spharm-w{target}-{idx}"))
        .build()
        .map(Arc::new)
        .map_err(|err| format!("failed to build Rayon thread pool ({target} threads): {err}"))?;
    let mut guard = pool_cache()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = guard.entry(target).or_insert_with(|| Arc::clone(&built));
    Ok(Arc::clone(entry))
}

#[inline(never)]
fn run_on_pool_erased(
    num_threads: usize,
    fallback_inline: bool,
    body: &mut (dyn FnMut() + Send),
) -> Result<(), String> {
    match get_or_create_pool(num_threads) {
        Ok(pool) => {
            pool.install(|| body());
            Ok(())
        }
        Err(_) if fallback_inline => {
            body();
            Ok(())
        }
        Err(err) => Err(err),
    }
}

/// Execute `f` inside a cached bounded Rayon thread pool when `workers` is `Some(n)`,
/// or directly on the global Rayon pool with zero dispatch overhead when `workers` is `None`.
pub fn run_with_workers<F, R>(workers: Option<usize>, f: F) -> Result<R, String>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    match workers {
        None => Ok(f()),
        Some(0) => Err("workers must not be zero".to_string()),
        Some(n) => {
            let mut func = Some(f);
            let mut out: Option<R> = None;
            let mut runner = || {
                if let Some(work) = func.take() {
                    out = Some(work());
                }
            };
            run_on_pool_erased(n, false, &mut runner)?;
            out.ok_or_else(|| "scoped worker closure did not execute".to_string())
        }
    }
}

/// Execute `f` inside a cached bounded Rayon thread pool when `workers` is `Some(n)`,
/// falling back to the global pool if building the scoped pool fails.
#[inline]
pub fn run_with_workers_or_fallback<F, R>(workers: Option<usize>, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    match workers {
        None | Some(0) => f(),
        Some(n) => {
            let mut func = Some(f);
            let mut out = MaybeUninit::<R>::uninit();
            let mut runner = || {
                if let Some(work) = func.take() {
                    out.write(work());
                }
            };
            let _ = run_on_pool_erased(n, true, &mut runner);
            // SAFETY: With `fallback_inline = true`, `run_on_pool_erased` always invokes `runner`
            // exactly once before returning (or unwinds without reaching this point), so `out` is
            // initialized.
            unsafe { out.assume_init() }
        }
    }
}

/// Choose the number of workers for `n_items` independent work units.
#[inline]
pub fn worker_count(n_items: usize) -> usize {
    if n_items <= 1 {
        n_items
    } else {
        active_threads().min(n_items)
    }
}

/// Execute `body(worker_id)` on `n_workers` threads (`0` runs on the calling thread).
///
/// Kept `#[inline(never)]` behind a `&dyn Fn` boundary so `rayon::scope` plumbing is compiled
/// exactly once across the entire workspace.
#[inline(never)]
pub fn run_workers(n_workers: usize, body: &(dyn Fn(usize) + Sync)) {
    if n_workers == 0 {
        return;
    }
    if n_workers == 1 {
        body(0);
        return;
    }
    rayon::scope(|s| {
        for wid in 1..n_workers {
            s.spawn(move |_| body(wid));
        }
        body(0);
    });
}

/// Claim indices `0..n_items` dynamically in contiguous batches of `chunk_size` across workers.
///
/// `body(worker_id, start, end)` receives disjoint half-open ranges covering `0..n_items`
/// exactly once.
#[inline(never)]
pub fn par_range_steal_chunks(
    n_items: usize,
    chunk_size: usize,
    body: &(dyn Fn(usize, usize, usize) + Sync),
) {
    if n_items == 0 {
        return;
    }
    let chunk = chunk_size.max(1);
    let n_chunks = n_items.div_ceil(chunk);
    let n_workers = worker_count(n_chunks);
    if n_workers <= 1 {
        body(0, 0, n_items);
        return;
    }
    let next = AtomicUsize::new(0);
    run_workers(n_workers, &|wid| loop {
        let start = next.fetch_add(chunk, Ordering::Relaxed);
        if start >= n_items {
            break;
        }
        let end = start.saturating_add(chunk).min(n_items);
        body(wid, start, end);
    });
}

/// Convenience wrapper over [`par_range_steal_chunks`] invoking `body(idx)` for each `0..n_items`.
#[inline]
pub fn par_for_each_index(n_items: usize, chunk_size: usize, body: impl Fn(usize) + Sync) {
    par_range_steal_chunks(n_items, chunk_size, &|_wid, start, end| {
        for idx in start..end {
            body(idx);
        }
    });
}

/// Run `body(&mut scratch, idx)` over `0..n_items`, allocating `S` once per worker thread and
/// dropping it on that same worker thread.
#[inline]
pub fn par_for_each_index_init<S, Init, F>(n_items: usize, chunk_size: usize, init: Init, body: F)
where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize) + Sync,
{
    if n_items == 0 {
        return;
    }
    let chunk = chunk_size.max(1);
    let n_chunks = n_items.div_ceil(chunk);
    let n_workers = worker_count(n_chunks);
    if n_workers <= 1 {
        let mut scratch = init();
        for idx in 0..n_items {
            body(&mut scratch, idx);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    run_workers(n_workers, &|_wid| {
        let mut scratch = init();
        loop {
            let start = next.fetch_add(chunk, Ordering::Relaxed);
            if start >= n_items {
                break;
            }
            let end = start.saturating_add(chunk).min(n_items);
            for idx in start..end {
                body(&mut scratch, idx);
            }
        }
    });
}

/// Fallible counterpart to [`par_for_each_index_init`] stopping early once any worker returns
/// `Err` and returning the first error encountered.
#[inline]
pub fn try_par_for_each_index_init<S, Init, F>(
    n_items: usize,
    chunk_size: usize,
    init: Init,
    body: F,
) -> Result<(), String>
where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize) -> Result<(), String> + Sync,
{
    if n_items == 0 {
        return Ok(());
    }
    let chunk = chunk_size.max(1);
    let n_chunks = n_items.div_ceil(chunk);
    let n_workers = worker_count(n_chunks);
    if n_workers <= 1 {
        let mut scratch = init();
        for idx in 0..n_items {
            body(&mut scratch, idx)?;
        }
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    run_workers(n_workers, &|_wid| {
        let mut scratch = init();
        loop {
            if failed.load(Ordering::Relaxed) {
                break;
            }
            let start = next.fetch_add(chunk, Ordering::Relaxed);
            if start >= n_items {
                break;
            }
            let end = start.saturating_add(chunk).min(n_items);
            for idx in start..end {
                if failed.load(Ordering::Relaxed) {
                    return;
                }
                if let Err(err) = body(&mut scratch, idx) {
                    failed.store(true, Ordering::Relaxed);
                    let mut guard = first_err
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if guard.is_none() {
                        *guard = Some(err);
                    }
                    return;
                }
            }
        }
    });
    let err = first_err
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match err {
        Some(msg) => Err(msg),
        None => Ok(()),
    }
}

/// Disjoint mutable slice handle granting lock-free chunk-by-chunk access across workers.
struct DisjointSlice<'a, T> {
    cell: &'a UnsafeCell<[T]>,
    len: usize,
}

// SAFETY: `DisjointSlice` is only constructed inside this module and shared across scoped
// workers that claim strictly disjoint indices via `AtomicUsize::fetch_add`.
unsafe impl<T: Send> Sync for DisjointSlice<'_, T> {}

impl<'a, T> DisjointSlice<'a, T> {
    #[inline]
    fn new(slice: &'a mut [T]) -> Self {
        let len = slice.len();
        let cell = UnsafeCell::from_mut(slice);
        Self { cell, len }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn elem_mut(&self, idx: usize) -> &mut T {
        debug_assert!(idx < self.len);
        // SAFETY: Caller guarantees `idx < self.len` and unique ownership of slot `idx`.
        // Deriving the raw pointer from `UnsafeCell<[T]>` preserves provenance over all slots.
        unsafe { &mut *self.cell.get().cast::<T>().add(idx) }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn chunk_mut(&self, idx: usize, chunk: usize) -> &mut [T] {
        let start = idx.saturating_mul(chunk);
        debug_assert!(start < self.len);
        let end = start.saturating_add(chunk).min(self.len);
        let count = end - start;
        // SAFETY: Caller guarantees `[start, end)` is in bounds and uniquely claimed.
        unsafe { std::slice::from_raw_parts_mut(self.cell.get().cast::<T>().add(start), count) }
    }
}

#[repr(align(128))]
struct AlignedSlot<S>(UnsafeCell<Option<S>>);

/// Lock-free per-worker scratch pool reused across repeated parallel waves
/// (for example `m`-windows and V/W phases in regular on-the-fly transforms).
///
/// Each slot is 128-byte aligned to avoid false sharing across cache lines and adjacent-line
/// prefetchers; `with_slot` moves `S` onto the calling worker's stack for the duration of the
/// callback and restores it via a drop guard.
pub struct WorkerScratch<S> {
    slots: Vec<AlignedSlot<S>>,
}

// SAFETY: Each slot `wid` is accessed exclusively by the worker holding unique `wid` during a
// single `run_workers` call, and `Drop` runs only after all scoped workers have joined.
unsafe impl<S: Send> Sync for WorkerScratch<S> {}

impl<S> WorkerScratch<S> {
    /// Allocate `n_workers` empty slots (at least `1`).
    pub fn new(n_workers: usize) -> Self {
        let cap = n_workers.max(1);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(AlignedSlot(UnsafeCell::new(None)));
        }
        Self { slots }
    }

    #[inline]
    unsafe fn with_slot<Init, R>(&self, wid: usize, init: Init, f: impl FnOnce(&mut S) -> R) -> R
    where
        Init: FnOnce() -> S,
    {
        debug_assert!(wid < self.slots.len());
        // SAFETY: Caller guarantees unique access to slot `wid` inside `run_workers`.
        let slot = unsafe { &mut *self.slots[wid].0.get() };
        let mut value = slot.take().unwrap_or_else(init);
        let res = f(&mut value);
        *slot = Some(value);
        res
    }

    /// Number of worker slots managed by this pool.
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the pool contains zero slots.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// Apply `body(idx, &mut item)` to every element of `items` in parallel.
#[inline]
pub fn par_slice_mut<T: Send, F: Fn(usize, &mut T) + Sync>(
    items: &mut [T],
    chunk_size: usize,
    body: F,
) {
    let n = items.len();
    if n == 0 {
        return;
    }
    let slots = DisjointSlice::new(items);
    par_for_each_index(n, chunk_size, |idx| {
        // SAFETY: Each `idx` in `0..n` is claimed exactly once.
        let elem = unsafe { slots.elem_mut(idx) };
        body(idx, elem);
    });
}

/// Apply `body(&mut scratch, idx, &mut item)` to every element of `items` in parallel.
#[inline]
pub fn par_slice_mut_init<T: Send, S, Init, F>(
    items: &mut [T],
    chunk_size: usize,
    init: Init,
    body: F,
) where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut T) + Sync,
{
    let n = items.len();
    if n == 0 {
        return;
    }
    let slots = DisjointSlice::new(items);
    par_for_each_index_init(n, chunk_size, init, |scratch, idx| {
        // SAFETY: Each `idx` in `0..n` is claimed at most once.
        let elem = unsafe { slots.elem_mut(idx) };
        body(scratch, idx, elem);
    });
}

/// Apply `body(&mut scratch, idx, &mut item)` using a reusable lock-free [`WorkerScratch`] pool.
#[inline]
pub fn par_slice_mut_with_pool<T: Send, S: Send, Init, F>(
    pool: &WorkerScratch<S>,
    items: &mut [T],
    chunk_size: usize,
    init: Init,
    body: F,
) where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut T) + Sync,
{
    let n = items.len();
    if n == 0 {
        return;
    }
    let chunk = chunk_size.max(1);
    let n_chunks = n.div_ceil(chunk);
    let n_workers = worker_count(n_chunks).min(pool.len());
    let slots = DisjointSlice::new(items);
    if n_workers <= 1 {
        // SAFETY: Single-threaded access to slot 0.
        unsafe {
            pool.with_slot(0, init, |scratch| {
                for idx in 0..n {
                    body(scratch, idx, slots.elem_mut(idx));
                }
            });
        }
        return;
    }
    let next = AtomicUsize::new(0);
    run_workers(n_workers, &|wid| {
        // SAFETY: `wid` is unique per thread in `run_workers` and `< pool.len()`.
        unsafe {
            pool.with_slot(wid, &init, |scratch| loop {
                let start = next.fetch_add(chunk, Ordering::Relaxed);
                if start >= n {
                    break;
                }
                let end = start.saturating_add(chunk).min(n);
                for idx in start..end {
                    body(scratch, idx, slots.elem_mut(idx));
                }
            });
        }
    });
}

/// Fallible counterpart to [`par_slice_mut_init`].
#[inline]
pub fn try_par_slice_mut_init<T: Send, S, Init, F>(
    items: &mut [T],
    chunk_size: usize,
    init: Init,
    body: F,
) -> Result<(), String>
where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut T) -> Result<(), String> + Sync,
{
    let n = items.len();
    if n == 0 {
        return Ok(());
    }
    let slots = DisjointSlice::new(items);
    try_par_for_each_index_init(n, chunk_size, init, |scratch, idx| {
        // SAFETY: Each `idx` in `0..n` is claimed at most once.
        let elem = unsafe { slots.elem_mut(idx) };
        body(scratch, idx, elem)
    })
}

/// Apply `body(idx, &mut a, &mut b)` across two equal-length slices in parallel.
#[inline]
pub fn par_zip2_slice_mut<A: Send, B: Send, F>(a: &mut [A], b: &mut [B], chunk_size: usize, body: F)
where
    F: Fn(usize, &mut A, &mut B) + Sync,
{
    let n = a.len().min(b.len());
    if n == 0 {
        return;
    }
    let sa = DisjointSlice::new(a);
    let sb = DisjointSlice::new(b);
    par_for_each_index(n, chunk_size, |idx| {
        // SAFETY: Each `idx` in `0..n` is claimed exactly once.
        unsafe { body(idx, sa.elem_mut(idx), sb.elem_mut(idx)) };
    });
}

/// Apply `body(&mut scratch, idx, &mut a, &mut b)` across two equal-length slices in parallel.
#[inline]
pub fn par_zip2_slice_mut_init<A: Send, B: Send, S, Init, F>(
    a: &mut [A],
    b: &mut [B],
    chunk_size: usize,
    init: Init,
    body: F,
) where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut A, &mut B) + Sync,
{
    let n = a.len().min(b.len());
    if n == 0 {
        return;
    }
    let sa = DisjointSlice::new(a);
    let sb = DisjointSlice::new(b);
    par_for_each_index_init(n, chunk_size, init, |scratch, idx| {
        // SAFETY: Each `idx` in `0..n` is claimed at most once.
        unsafe { body(scratch, idx, sa.elem_mut(idx), sb.elem_mut(idx)) };
    });
}

/// Fallible counterpart to [`par_zip2_slice_mut_init`].
#[inline]
pub fn try_par_zip2_slice_mut_init<A: Send, B: Send, S, Init, F>(
    a: &mut [A],
    b: &mut [B],
    chunk_size: usize,
    init: Init,
    body: F,
) -> Result<(), String>
where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut A, &mut B) -> Result<(), String> + Sync,
{
    let n = a.len().min(b.len());
    if n == 0 {
        return Ok(());
    }
    let sa = DisjointSlice::new(a);
    let sb = DisjointSlice::new(b);
    try_par_for_each_index_init(n, chunk_size, init, |scratch, idx| {
        // SAFETY: Each `idx` in `0..n` is claimed at most once.
        unsafe { body(scratch, idx, sa.elem_mut(idx), sb.elem_mut(idx)) }
    })
}

/// Apply `body(&mut scratch, idx, &mut a, &mut b, &mut c, &mut d)` across four slices in parallel.
#[inline]
pub fn par_zip4_slice_mut_init<A: Send, B: Send, C: Send, D: Send, S, Init, F>(
    a: &mut [A],
    b: &mut [B],
    c: &mut [C],
    d: &mut [D],
    chunk_size: usize,
    init: Init,
    body: F,
) where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut A, &mut B, &mut C, &mut D) + Sync,
{
    let n = a.len().min(b.len()).min(c.len()).min(d.len());
    if n == 0 {
        return;
    }
    let sa = DisjointSlice::new(a);
    let sb = DisjointSlice::new(b);
    let sc = DisjointSlice::new(c);
    let sd = DisjointSlice::new(d);
    par_for_each_index_init(n, chunk_size, init, |scratch, idx| {
        // SAFETY: Each `idx` in `0..n` is claimed at most once.
        unsafe {
            body(
                scratch,
                idx,
                sa.elem_mut(idx),
                sb.elem_mut(idx),
                sc.elem_mut(idx),
                sd.elem_mut(idx),
            );
        }
    });
}

/// Apply `body(chunk_idx, &mut chunk)` to each `chunk_size` chunk of `slice` in parallel.
///
/// Uses coarse atomic batch claiming when `n_chunks` greatly exceeds the active thread count so
/// large homogeneous row loops keep contiguous cache locality and avoid per-row atomic contention.
#[inline]
pub fn par_chunks_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    slice: &mut [T],
    chunk_size: usize,
    body: F,
) {
    if slice.is_empty() || chunk_size == 0 {
        return;
    }
    let n_chunks = slice.len().div_ceil(chunk_size);
    let n_workers = worker_count(n_chunks);
    let batch = if n_workers > 1 {
        (n_chunks / n_workers.saturating_mul(8)).max(1)
    } else {
        1
    };
    let slots = DisjointSlice::new(slice);
    par_for_each_index(n_chunks, batch, |idx| {
        // SAFETY: Each `idx` in `0..n_chunks` maps to a unique disjoint chunk.
        let chunk = unsafe { slots.chunk_mut(idx, chunk_size) };
        body(idx, chunk);
    });
}

/// Apply `body(&mut scratch, chunk_idx, &mut chunk)` to each chunk of `slice` in parallel.
#[inline]
pub fn par_chunks_mut_init<T: Send, S, Init, F>(
    slice: &mut [T],
    chunk_size: usize,
    init: Init,
    body: F,
) where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [T]) + Sync,
{
    if slice.is_empty() || chunk_size == 0 {
        return;
    }
    let n_chunks = slice.len().div_ceil(chunk_size);
    let slots = DisjointSlice::new(slice);
    par_for_each_index_init(n_chunks, 1, init, |scratch, idx| {
        // SAFETY: Each `idx` in `0..n_chunks` maps to a unique disjoint chunk.
        let chunk = unsafe { slots.chunk_mut(idx, chunk_size) };
        body(scratch, idx, chunk);
    });
}

/// Fallible counterpart to [`par_chunks_mut_init`].
#[inline]
pub fn try_par_chunks_mut_init<T: Send, S, Init, F>(
    slice: &mut [T],
    chunk_size: usize,
    init: Init,
    body: F,
) -> Result<(), String>
where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [T]) -> Result<(), String> + Sync,
{
    if slice.is_empty() || chunk_size == 0 {
        return Ok(());
    }
    let n_chunks = slice.len().div_ceil(chunk_size);
    let slots = DisjointSlice::new(slice);
    try_par_for_each_index_init(n_chunks, 1, init, |scratch, idx| {
        // SAFETY: Each `idx` in `0..n_chunks` maps to a unique disjoint chunk.
        let chunk = unsafe { slots.chunk_mut(idx, chunk_size) };
        body(scratch, idx, chunk)
    })
}

/// Apply `body(idx, &mut chunk_a, &chunk_b)` across a mutable and immutable chunked slice pair.
#[inline]
pub fn par_zip2_chunks_mut_ro<A: Send, B: Sync, F>(
    a: &mut [A],
    chunk_a: usize,
    b: &[B],
    chunk_b: usize,
    body: F,
) where
    F: Fn(usize, &mut [A], &[B]) + Sync,
{
    if chunk_a == 0 || chunk_b == 0 {
        return;
    }
    let n_chunks = a.len().div_ceil(chunk_a).min(b.len().div_ceil(chunk_b));
    if n_chunks == 0 {
        return;
    }
    let sa = DisjointSlice::new(a);
    par_for_each_index(n_chunks, 1, |idx| {
        let start = idx.saturating_mul(chunk_b);
        let end = start.saturating_add(chunk_b).min(b.len());
        // SAFETY: Each `idx` in `0..n_chunks` maps to a unique disjoint chunk in `a`.
        unsafe { body(idx, sa.chunk_mut(idx, chunk_a), &b[start..end]) };
    });
}

/// Apply `body(idx, &mut chunk_a, &mut chunk_b)` across paired chunked slices in parallel.
#[inline]
pub fn par_zip2_chunks_mut<A: Send, B: Send, F>(
    a: &mut [A],
    chunk_a: usize,
    b: &mut [B],
    chunk_b: usize,
    body: F,
) where
    F: Fn(usize, &mut [A], &mut [B]) + Sync,
{
    if chunk_a == 0 || chunk_b == 0 {
        return;
    }
    let n_chunks = a.len().div_ceil(chunk_a).min(b.len().div_ceil(chunk_b));
    if n_chunks == 0 {
        return;
    }
    let sa = DisjointSlice::new(a);
    let sb = DisjointSlice::new(b);
    par_for_each_index(n_chunks, 1, |idx| {
        // SAFETY: Each `idx` in `0..n_chunks` maps to unique disjoint chunks in both slices.
        unsafe { body(idx, sa.chunk_mut(idx, chunk_a), sb.chunk_mut(idx, chunk_b)) };
    });
}

/// Apply `body(&mut scratch, idx, &mut chunk_a, &mut chunk_b)` across paired chunked slices.
#[inline]
pub fn par_zip2_chunks_mut_init<A: Send, B: Send, S, Init, F>(
    a: &mut [A],
    chunk_a: usize,
    b: &mut [B],
    chunk_b: usize,
    init: Init,
    body: F,
) where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [A], &mut [B]) + Sync,
{
    if chunk_a == 0 || chunk_b == 0 {
        return;
    }
    let n_chunks = a.len().div_ceil(chunk_a).min(b.len().div_ceil(chunk_b));
    if n_chunks == 0 {
        return;
    }
    let sa = DisjointSlice::new(a);
    let sb = DisjointSlice::new(b);
    par_for_each_index_init(n_chunks, 1, init, |scratch, idx| {
        // SAFETY: Each `idx` in `0..n_chunks` maps to unique disjoint chunks in both slices.
        unsafe {
            body(
                scratch,
                idx,
                sa.chunk_mut(idx, chunk_a),
                sb.chunk_mut(idx, chunk_b),
            )
        };
    });
}

/// Fallible counterpart to [`par_zip2_chunks_mut_init`].
#[inline]
pub fn try_par_zip2_chunks_mut_init<A: Send, B: Send, S, Init, F>(
    a: &mut [A],
    chunk_a: usize,
    b: &mut [B],
    chunk_b: usize,
    init: Init,
    body: F,
) -> Result<(), String>
where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [A], &mut [B]) -> Result<(), String> + Sync,
{
    if chunk_a == 0 || chunk_b == 0 {
        return Ok(());
    }
    let n_chunks = a.len().div_ceil(chunk_a).min(b.len().div_ceil(chunk_b));
    if n_chunks == 0 {
        return Ok(());
    }
    let sa = DisjointSlice::new(a);
    let sb = DisjointSlice::new(b);
    try_par_for_each_index_init(n_chunks, 1, init, |scratch, idx| {
        // SAFETY: Each `idx` in `0..n_chunks` maps to unique disjoint chunks in both slices.
        unsafe {
            body(
                scratch,
                idx,
                sa.chunk_mut(idx, chunk_a),
                sb.chunk_mut(idx, chunk_b),
            )
        }
    })
}

/// Apply `body(idx, &mut ca, &mut cb, &mut cc, &mut cd)` across four chunked slices in parallel.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn par_zip4_chunks_mut<A: Send, B: Send, C: Send, D: Send, F>(
    a: &mut [A],
    chunk_a: usize,
    b: &mut [B],
    chunk_b: usize,
    c: &mut [C],
    chunk_c: usize,
    d: &mut [D],
    chunk_d: usize,
    body: F,
) where
    F: Fn(usize, &mut [A], &mut [B], &mut [C], &mut [D]) + Sync,
{
    if chunk_a == 0 || chunk_b == 0 || chunk_c == 0 || chunk_d == 0 {
        return;
    }
    let n_chunks = a
        .len()
        .div_ceil(chunk_a)
        .min(b.len().div_ceil(chunk_b))
        .min(c.len().div_ceil(chunk_c))
        .min(d.len().div_ceil(chunk_d));
    if n_chunks == 0 {
        return;
    }
    let sa = DisjointSlice::new(a);
    let sb = DisjointSlice::new(b);
    let sc = DisjointSlice::new(c);
    let sd = DisjointSlice::new(d);
    par_for_each_index(n_chunks, 1, |idx| {
        // SAFETY: Each `idx` in `0..n_chunks` maps to unique disjoint chunks in all four slices.
        unsafe {
            body(
                idx,
                sa.chunk_mut(idx, chunk_a),
                sb.chunk_mut(idx, chunk_b),
                sc.chunk_mut(idx, chunk_c),
                sd.chunk_mut(idx, chunk_d),
            );
        }
    });
}

/// Fallible counterpart to [`par_zip4_chunks_mut`] with `O(n_workers)` per-worker scratch.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn try_par_zip4_chunks_mut_init<A: Send, B: Send, C: Send, D: Send, S, Init, F>(
    a: &mut [A],
    chunk_a: usize,
    b: &mut [B],
    chunk_b: usize,
    c: &mut [C],
    chunk_c: usize,
    d: &mut [D],
    chunk_d: usize,
    init: Init,
    body: F,
) -> Result<(), String>
where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [A], &mut [B], &mut [C], &mut [D]) -> Result<(), String> + Sync,
{
    if chunk_a == 0 || chunk_b == 0 || chunk_c == 0 || chunk_d == 0 {
        return Ok(());
    }
    let n_chunks = a
        .len()
        .div_ceil(chunk_a)
        .min(b.len().div_ceil(chunk_b))
        .min(c.len().div_ceil(chunk_c))
        .min(d.len().div_ceil(chunk_d));
    if n_chunks == 0 {
        return Ok(());
    }
    let sa = DisjointSlice::new(a);
    let sb = DisjointSlice::new(b);
    let sc = DisjointSlice::new(c);
    let sd = DisjointSlice::new(d);
    try_par_for_each_index_init(n_chunks, 1, init, |scratch, idx| {
        // SAFETY: Each `idx` in `0..n_chunks` maps to unique disjoint chunks in all four slices.
        unsafe {
            body(
                scratch,
                idx,
                sa.chunk_mut(idx, chunk_a),
                sb.chunk_mut(idx, chunk_b),
                sc.chunk_mut(idx, chunk_c),
                sd.chunk_mut(idx, chunk_d),
            )
        }
    })
}

/// Apply `body(&mut scratch, idx, &mut ca, &mut cb, &mut cc, &mut cd)` across four chunked slices.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn par_zip4_chunks_mut_init<A: Send, B: Send, C: Send, D: Send, S, Init, F>(
    a: &mut [A],
    chunk_a: usize,
    b: &mut [B],
    chunk_b: usize,
    c: &mut [C],
    chunk_c: usize,
    d: &mut [D],
    chunk_d: usize,
    init: Init,
    body: F,
) where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [A], &mut [B], &mut [C], &mut [D]) + Sync,
{
    if chunk_a == 0 || chunk_b == 0 || chunk_c == 0 || chunk_d == 0 {
        return;
    }
    let n_chunks = a
        .len()
        .div_ceil(chunk_a)
        .min(b.len().div_ceil(chunk_b))
        .min(c.len().div_ceil(chunk_c))
        .min(d.len().div_ceil(chunk_d));
    if n_chunks == 0 {
        return;
    }
    let sa = DisjointSlice::new(a);
    let sb = DisjointSlice::new(b);
    let sc = DisjointSlice::new(c);
    let sd = DisjointSlice::new(d);
    par_for_each_index_init(n_chunks, 1, init, |scratch, idx| {
        // SAFETY: Each `idx` in `0..n_chunks` maps to unique disjoint chunks in all four slices.
        unsafe {
            body(
                scratch,
                idx,
                sa.chunk_mut(idx, chunk_a),
                sb.chunk_mut(idx, chunk_b),
                sc.chunk_mut(idx, chunk_c),
                sd.chunk_mut(idx, chunk_d),
            );
        }
    });
}

/// Map `items` in parallel into a `Vec<R>` preserving input order.
#[inline]
pub fn par_map_vec<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], body: F) -> Vec<R> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out: Vec<Option<R>> = Vec::with_capacity(n);
    out.resize_with(n, || None);
    let slots = DisjointSlice::new(&mut out);
    par_for_each_index(n, 1, |idx| {
        let val = body(&items[idx]);
        // SAFETY: Each `idx` in `0..n` is claimed exactly once.
        let slot = unsafe { slots.elem_mut(idx) };
        *slot = Some(val);
    });
    out.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_for_each_index_visits_every_slot_once() {
        let n = 137usize;
        let mut counts: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        par_for_each_index(n, 7, |i| {
            counts[i].fetch_add(1, Ordering::Relaxed);
        });
        for c in &mut counts {
            assert_eq!(*c.get_mut(), 1);
        }
    }

    #[test]
    fn test_par_chunks_mut_init_handles_tail_and_worker_scratch() {
        let mut data = vec![0usize; 103];
        let inits = AtomicUsize::new(0);
        par_chunks_mut_init(
            &mut data,
            16,
            || {
                inits.fetch_add(1, Ordering::Relaxed);
                1usize
            },
            |s, idx, chunk| {
                for (k, v) in chunk.iter_mut().enumerate() {
                    *v = idx * 16 + k + *s;
                }
            },
        );
        for (i, &v) in data.iter().enumerate() {
            assert_eq!(v, i + 1);
        }
        assert!(inits.load(Ordering::Relaxed) >= 1);
        assert!(inits.load(Ordering::Relaxed) <= active_threads().min(7));
    }

    #[test]
    fn test_try_par_slice_mut_init_propagates_error() {
        let mut data = vec![0usize; 64];
        let res = try_par_slice_mut_init(
            &mut data,
            4,
            || (),
            |(), idx, slot| {
                if idx == 19 {
                    return Err("boom".to_string());
                }
                *slot = idx + 1;
                Ok(())
            },
        );
        assert_eq!(res.as_ref().map_err(String::as_str), Err("boom"));
    }

    #[test]
    fn test_par_map_vec_and_worker_scratch_pool_reuse() {
        let src: Vec<usize> = (0..31).collect();
        let out = par_map_vec(&src, |&x| x * x + 3);
        let expected: Vec<usize> = (0..31).map(|x| x * x + 3).collect();
        assert_eq!(out, expected);

        let nw = active_threads().min(4);
        let pool = WorkerScratch::<usize>::new(nw);
        let inits = AtomicUsize::new(0);
        let mut items = vec![0usize; 17];
        for _ in 0..3 {
            par_slice_mut_with_pool(
                &pool,
                &mut items,
                2,
                || {
                    inits.fetch_add(1, Ordering::Relaxed);
                    10usize
                },
                |slot, _idx, out_val| {
                    *slot += 1;
                    *out_val = *slot;
                },
            );
        }
        assert!(inits.load(Ordering::Relaxed) <= nw);
        assert!(items.iter().all(|&v| v > 10));
    }
}
