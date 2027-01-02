//! Thread-safe per-engine scratch workspace pool for spherical harmonic transforms.
//!
//! Transform calls on [`crate::engine::FullGridEngine`] and [`crate::reduced::ReducedEngine`]
//! require several temporary tile buffers (`f_even`, `f_odd`, `spec_tri`, FFT staging buffers,
//! and vector RHS/harmonic buffers). Allocating and dropping these large vectors on every call
//! triggers repeated `mmap`/`munmap` and kernel minor page faults.
//!
//! [`PrecisionScratchPools`] embeds bounded `f32` and `f64` [`ScratchPool`] instances inside each
//! engine while preserving `Sync` and never holding a lock during transform computation. Each
//! checkout returns an RAII [`ScratchGuard`] that returns buffers to the pool on normal exit or
//! early error return, trimming oversized buffers and capping the number of retained workspaces.

use std::ops::{Deref, DerefMut};
use std::sync::Mutex;

use num_complex::Complex;

use crate::engine::{analysis_scratch_budget_bytes, synthesis_scratch_budget_bytes};
use crate::precision::ShtFloat;

/// Default maximum number of workspaces retained per precision pool on a single engine.
pub(crate) const DEFAULT_MAX_POOLED_WORKSPACES: usize = 4;

/// Reusable tile-scoped scratch buffers for one transform invocation at precision `T`.
pub(crate) struct ScratchWorkspace<T: ShtFloat> {
    real0: Vec<T>,
    real1: Vec<T>,
    real2: Vec<T>,
    real3: Vec<T>,
    real4: Vec<T>,
    cpx0: Vec<Complex<T>>,
    cpx1: Vec<Complex<T>>,
    cpx2: Vec<Complex<T>>,
    cpx3: Vec<Complex<T>>,
}

/// Ensure `buf` has length at least `len` (growing with `zero` only when needed) and return
/// the active prefix `&mut buf[..len]`.
#[inline]
fn ensure_slice<U: Copy>(buf: &mut Vec<U>, len: usize, zero: U) -> &mut [U] {
    if buf.len() < len {
        buf.resize(len, zero);
    }
    &mut buf[..len]
}

impl<T: ShtFloat> ScratchWorkspace<T> {
    /// Create an empty workspace with zero allocated capacity.
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            real0: Vec::new(),
            real1: Vec::new(),
            real2: Vec::new(),
            real3: Vec::new(),
            real4: Vec::new(),
            cpx0: Vec::new(),
            cpx1: Vec::new(),
            cpx2: Vec::new(),
            cpx3: Vec::new(),
        }
    }

    /// Borrow 2 real tile buffers (`f_even`, `f_odd` or `vw_e_buf`, `vw_o_buf`).
    #[inline]
    pub(crate) fn real_pair(&mut self, len0: usize, len1: usize) -> (&mut [T], &mut [T]) {
        (
            ensure_slice(&mut self.real0, len0, T::ZERO),
            ensure_slice(&mut self.real1, len1, T::ZERO),
        )
    }

    /// Borrow 4 real tile buffers (`sp_e`, `sp_o`, `sdp_e`, `sdp_o`).
    #[inline]
    pub(crate) fn real_quad(
        &mut self,
        len0: usize,
        len1: usize,
        len2: usize,
        len3: usize,
    ) -> (&mut [T], &mut [T], &mut [T], &mut [T]) {
        (
            ensure_slice(&mut self.real0, len0, T::ZERO),
            ensure_slice(&mut self.real1, len1, T::ZERO),
            ensure_slice(&mut self.real2, len2, T::ZERO),
            ensure_slice(&mut self.real3, len3, T::ZERO),
        )
    }

    /// Borrow 3 real and 2 complex tile buffers for scalar analysis (`grdtospec`):
    /// `(f_even, f_odd, spec_tri, fft_even_ki, fft_odd_ki)`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub(crate) fn scalar_analysis(
        &mut self,
        r0: usize,
        r1: usize,
        r2: usize,
        c0: usize,
        c1: usize,
    ) -> (
        &mut [T],
        &mut [T],
        &mut [T],
        &mut [Complex<T>],
        &mut [Complex<T>],
    ) {
        (
            ensure_slice(&mut self.real0, r0, T::ZERO),
            ensure_slice(&mut self.real1, r1, T::ZERO),
            ensure_slice(&mut self.real2, r2, T::ZERO),
            ensure_slice(&mut self.cpx0, c0, T::complex_zero()),
            ensure_slice(&mut self.cpx1, c1, T::complex_zero()),
        )
    }

    /// Borrow 5 real and 4 complex tile buffers for vector analysis (`getvrtdivspec`):
    /// `(rhs0, rhs1, rhs2, rhs3, spec_tri, fft0, fft1, fft2, fft3)`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[inline]
    pub(crate) fn vector_analysis(
        &mut self,
        r0: usize,
        r1: usize,
        r2: usize,
        r3: usize,
        r4: usize,
        c0: usize,
        c1: usize,
        c2: usize,
        c3: usize,
    ) -> (
        &mut [T],
        &mut [T],
        &mut [T],
        &mut [T],
        &mut [T],
        &mut [Complex<T>],
        &mut [Complex<T>],
        &mut [Complex<T>],
        &mut [Complex<T>],
    ) {
        (
            ensure_slice(&mut self.real0, r0, T::ZERO),
            ensure_slice(&mut self.real1, r1, T::ZERO),
            ensure_slice(&mut self.real2, r2, T::ZERO),
            ensure_slice(&mut self.real3, r3, T::ZERO),
            ensure_slice(&mut self.real4, r4, T::ZERO),
            ensure_slice(&mut self.cpx0, c0, T::complex_zero()),
            ensure_slice(&mut self.cpx1, c1, T::complex_zero()),
            ensure_slice(&mut self.cpx2, c2, T::complex_zero()),
            ensure_slice(&mut self.cpx3, c3, T::complex_zero()),
        )
    }

    /// Total heap byte capacity currently retained across all buffers in this workspace.
    #[inline]
    pub(crate) fn allocated_bytes(&self) -> usize {
        let real_elems = self
            .real0
            .capacity()
            .saturating_add(self.real1.capacity())
            .saturating_add(self.real2.capacity())
            .saturating_add(self.real3.capacity())
            .saturating_add(self.real4.capacity());
        let cpx_elems = self
            .cpx0
            .capacity()
            .saturating_add(self.cpx1.capacity())
            .saturating_add(self.cpx2.capacity())
            .saturating_add(self.cpx3.capacity());
        real_elems
            .saturating_mul(std::mem::size_of::<T>())
            .saturating_add(cpx_elems.saturating_mul(std::mem::size_of::<Complex<T>>()))
    }

    /// Release the largest buffers until `allocated_bytes() <= max_bytes`.
    pub(crate) fn trim_to_budget(&mut self, max_bytes: usize) {
        while self.allocated_bytes() > max_bytes {
            let real_b = std::mem::size_of::<T>();
            let cpx_b = std::mem::size_of::<Complex<T>>();
            let sizes = [
                self.real0.capacity().saturating_mul(real_b),
                self.real1.capacity().saturating_mul(real_b),
                self.real2.capacity().saturating_mul(real_b),
                self.real3.capacity().saturating_mul(real_b),
                self.real4.capacity().saturating_mul(real_b),
                self.cpx0.capacity().saturating_mul(cpx_b),
                self.cpx1.capacity().saturating_mul(cpx_b),
                self.cpx2.capacity().saturating_mul(cpx_b),
                self.cpx3.capacity().saturating_mul(cpx_b),
            ];
            let mut max_idx = 0usize;
            let mut max_sz = sizes[0];
            for (i, &sz) in sizes.iter().enumerate().skip(1) {
                if sz > max_sz {
                    max_sz = sz;
                    max_idx = i;
                }
            }
            if max_sz == 0 {
                break;
            }
            match max_idx {
                0 => self.real0 = Vec::new(),
                1 => self.real1 = Vec::new(),
                2 => self.real2 = Vec::new(),
                3 => self.real3 = Vec::new(),
                4 => self.real4 = Vec::new(),
                5 => self.cpx0 = Vec::new(),
                6 => self.cpx1 = Vec::new(),
                7 => self.cpx2 = Vec::new(),
                _ => self.cpx3 = Vec::new(),
            }
        }
    }
}

/// Thread-safe, bounded pool of [`ScratchWorkspace<T>`] instances for one precision.
pub struct ScratchPool<T: ShtFloat> {
    workspaces: Mutex<Vec<ScratchWorkspace<T>>>,
    max_workspaces: usize,
    max_retained_bytes: usize,
}

impl<T: ShtFloat> ScratchPool<T> {
    /// Create a pool with explicit workspace-count and per-workspace byte-capacity limits.
    pub(crate) fn new(max_workspaces: usize, max_retained_bytes: usize) -> Self {
        Self {
            workspaces: Mutex::new(Vec::new()),
            max_workspaces,
            max_retained_bytes,
        }
    }

    /// Create a pool using the default workspace count and active synthesis + analysis scratch
    /// budgets as the per-workspace retention cap.
    pub(crate) fn with_defaults() -> Self {
        let max_bytes =
            synthesis_scratch_budget_bytes().saturating_add(analysis_scratch_budget_bytes());
        Self::new(DEFAULT_MAX_POOLED_WORKSPACES, max_bytes)
    }

    /// Check out an exclusive workspace from the pool, or allocate an empty one if the pool is
    /// empty. The mutex is held only for the `Vec::pop` call.
    pub(crate) fn checkout(&self) -> ScratchGuard<'_, T> {
        let ws = {
            let mut guard = self
                .workspaces
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.pop()
        }
        .unwrap_or_else(ScratchWorkspace::new);
        ScratchGuard {
            pool: self,
            workspace: ws,
        }
    }
}

/// RAII handle guarding an exclusive [`ScratchWorkspace<T>`] checked out from a [`ScratchPool<T>`].
///
/// Automatically trims oversized buffers and returns the workspace to its pool on drop (both on
/// normal completion and on early error exit), dropping excess workspaces outside the lock.
pub(crate) struct ScratchGuard<'a, T: ShtFloat> {
    pool: &'a ScratchPool<T>,
    workspace: ScratchWorkspace<T>,
}

impl<T: ShtFloat> Deref for ScratchGuard<'_, T> {
    type Target = ScratchWorkspace<T>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.workspace
    }
}

impl<T: ShtFloat> DerefMut for ScratchGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.workspace
    }
}

impl<T: ShtFloat> Drop for ScratchGuard<'_, T> {
    fn drop(&mut self) {
        let mut ws = std::mem::replace(&mut self.workspace, ScratchWorkspace::new());
        ws.trim_to_budget(self.pool.max_retained_bytes);
        if ws.allocated_bytes() == 0 || self.pool.max_workspaces == 0 {
            return;
        }
        let excess = {
            let mut guard = self
                .pool
                .workspaces
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.len() < self.pool.max_workspaces {
                guard.push(ws);
                None
            } else {
                Some(ws)
            }
        };
        drop(excess);
    }
}

/// Paired `f32` and `f64` scratch workspace pools embedded in each transform engine.
pub struct PrecisionScratchPools {
    pub(crate) f32_pool: ScratchPool<f32>,
    pub(crate) f64_pool: ScratchPool<f64>,
}

impl PrecisionScratchPools {
    /// Create paired `f32` and `f64` pools with default capacity limits.
    pub(crate) fn new() -> Self {
        Self {
            f32_pool: ScratchPool::with_defaults(),
            f64_pool: ScratchPool::with_defaults(),
        }
    }

    /// Check out an exclusive workspace for precision `T`.
    #[inline]
    pub(crate) fn checkout<T: ShtFloat>(&self) -> ScratchGuard<'_, T> {
        T::select_scratch_pool(self).checkout()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::FullGridEngine;
    use crate::reduced::ReducedEngine;

    #[test]
    fn test_engines_and_pools_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<FullGridEngine>();
        assert_send_sync::<ReducedEngine>();
        assert_send_sync::<ScratchPool<f32>>();
        assert_send_sync::<ScratchPool<f64>>();
        assert_send_sync::<PrecisionScratchPools>();
    }

    #[test]
    fn test_scratch_pool_reuses_warm_buffers_without_reallocation() {
        let pool = ScratchPool::<f64>::new(2, 1024 * 1024);
        let (ptr0, ptr1, cptr0) = {
            let mut ws = pool.checkout();
            let (r0, r1, _, c0, _) = ws.scalar_analysis(128, 64, 32, 48, 24);
            r0[0] = 1.5;
            r1[0] = 2.5;
            c0[0] = Complex::new(3.0, -4.0);
            (r0.as_ptr(), r1.as_ptr(), c0.as_ptr())
        };

        let mut ws2 = pool.checkout();
        let (r0, r1, _, c0, _) = ws2.scalar_analysis(128, 64, 32, 48, 24);
        assert_eq!(r0.as_ptr(), ptr0);
        assert_eq!(r1.as_ptr(), ptr1);
        assert_eq!(c0.as_ptr(), cptr0);
    }

    #[test]
    fn test_scratch_pool_raii_returns_workspace_on_early_error() {
        let pool = ScratchPool::<f32>::new(2, 1024 * 1024);
        let ptr_before = {
            let res: Result<*const f32, &str> = (|| {
                let mut ws = pool.checkout();
                let (a, _) = ws.real_pair(256, 128);
                let ptr = a.as_ptr();
                if ptr.is_null() {
                    return Ok(ptr);
                }
                Err("simulated early failure")
            })();
            assert!(res.is_err());
            let mut ws = pool.checkout();
            let (a, _) = ws.real_pair(256, 128);
            assert!(a.len() == 256);
            a.as_ptr()
        };

        let mut ws2 = pool.checkout();
        let (a, _) = ws2.real_pair(256, 128);
        assert_eq!(a.as_ptr(), ptr_before);
    }

    #[test]
    fn test_scratch_pool_caps_workspace_count_and_retained_bytes() {
        let pool = ScratchPool::<f64>::new(2, 4096);
        let mut g1 = pool.checkout();
        let mut g2 = pool.checkout();
        let mut g3 = pool.checkout();
        let mut g4 = pool.checkout();
        let _ = g1.real_pair(64, 64);
        let _ = g2.real_pair(64, 64);
        let _ = g3.real_pair(64, 64);
        let _ = g4.real_pair(64, 64);
        drop((g1, g2, g3, g4));

        let retained_count = pool
            .workspaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        assert_eq!(retained_count, 2);

        // Oversized spike exceeds 4096-byte budget and must be trimmed on return.
        let spike_pool = ScratchPool::<f64>::new(2, 4096);
        {
            let mut ws = spike_pool.checkout();
            let _ = ws.real_pair(2048, 32); // 16384 bytes + 256 bytes > 4096 bytes
        }
        let guard = spike_pool
            .workspaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(guard.len(), 1);
        assert!(guard[0].allocated_bytes() <= 4096);
        assert!(guard[0].allocated_bytes() >= 32 * std::mem::size_of::<f64>());
    }
}
