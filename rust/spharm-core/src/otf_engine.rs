//! On-the-fly ("computed") spherical harmonic transforms for `FullGridEngine`.
//!
//! Extracted into its own module with `#[inline(never)]` entry points so the default `stored`
//! hot paths in `engine.rs` retain compact instruction-cache locality and minimal `.text` size.

#[cfg(test)]
use std::cell::Cell;
use std::sync::Mutex;

use faer::Accum;
use num_complex::Complex;
use numpy::ndarray;
use spharm_math::parallel::{
    active_threads, par_chunks_mut, par_slice_mut_init, par_slice_mut_with_pool,
    par_zip2_chunks_mut, par_zip2_chunks_mut_init, WorkerScratch,
};

use spharm_math::otf::{rows_even_for_m, rows_odd_for_m, xnum_to_f64, FixedMState, GeometryTrig};
use spharm_math::regular_weights::{
    stream_regular_scalar_z_windowed, stream_regular_vector_zw_windowed,
};
use spharm_math::{GridType, ParityHarmonicTables};

use crate::engine::{
    compute_tile_size, fold_fft_scalar_tile, fold_fft_vector_tile, padded_stride, FullGridEngine,
    TypedTables, VectorMode, MAX_SCRATCH_BYTES, MAX_TILE_SIZE, PAR_WORK_THRESHOLD,
};
use crate::precision::ShtFloat;
use crate::spectral::spectral_offset;

#[cfg(test)]
thread_local! {
    static REGULAR_SCALAR_STREAM_CALLS: Cell<usize> = const { Cell::new(0) };
    static REGULAR_VECTOR_STREAM_CALLS: Cell<usize> = const { Cell::new(0) };
    static TEST_FOURIER_BUDGET_OVERRIDE: Cell<Option<usize>> = const { Cell::new(None) };
}

#[inline]
fn regular_fourier_budget_bytes() -> usize {
    #[cfg(test)]
    {
        if let Some(limit) = TEST_FOURIER_BUDGET_OVERRIDE.with(Cell::get) {
            return limit;
        }
    }
    MAX_SCRATCH_BYTES
}

/// Partition a window-local triangular workspace for `m in m_start..m_end` into
/// per-wavenumber mutable slices `(m, slice_of_len_(ntrunc + 1 - m) * cols)`.
fn split_window_triangular_mut<T>(
    buf: &mut [T],
    m_start: usize,
    m_end: usize,
    ntrunc: usize,
    cols: usize,
) -> Vec<(usize, &mut [T])> {
    let mut blocks = Vec::with_capacity(m_end.saturating_sub(m_start));
    let mut rem = buf;
    for m in m_start..m_end {
        let len = (ntrunc + 1 - m) * cols;
        let (head, tail) = rem.split_at_mut(len);
        blocks.push((m, head));
        rem = tail;
    }
    blocks
}

/// Latitude strip length used by L1-fused on-the-fly Legendre loops (`cols <= 4`).
const OTF_STRIP: usize = 64;

/// Degree micro-panel height used by batched on-the-fly Legendre GEMM loops (`cols > 4`).
const OTF_PANEL_NB: usize = 32;

/// Choose an adaptive zonal-wavenumber window size for regular-grid Clenshaw-Curtis streaming.
#[inline]
fn regular_window_m(ntrunc: usize, imid: usize) -> usize {
    let bytes_per_m = (ntrunc + 1) * imid * std::mem::size_of::<f64>();
    let raw = (16 * 1024 * 1024 / bytes_per_m.max(1)).clamp(2, 16);
    raw + (raw % 2)
}

/// Thread-local scratch buffers for vector micro-panel analysis.
struct VecPanelScratch<T> {
    state: FixedMState,
    v_row: Vec<f64>,
    w_row: Vec<f64>,
    v_e_blk: Vec<T>,
    w_e_blk: Vec<T>,
    v_o_blk: Vec<T>,
    w_o_blk: Vec<T>,
    gemm_tmp: Vec<T>,
}

/// Thread-local scratch buffers for vector micro-panel synthesis.
struct UvPanelScratch<T> {
    state: FixedMState,
    v_row: Vec<f64>,
    w_row: Vec<f64>,
    v_e_blk: Vec<T>,
    w_e_blk: Vec<T>,
    v_o_blk: Vec<T>,
    w_o_blk: Vec<T>,
    v_e_rhs: Vec<T>,
    w_e_rhs: Vec<T>,
    v_o_rhs: Vec<T>,
    w_o_rhs: Vec<T>,
}

/// Shared spectral inputs and geometry parameters for `getuv_computed`.
pub(crate) struct UvSpecCtx<'a, T> {
    pub(crate) vrtspec: Option<&'a ndarray::ArrayView2<'a, Complex<T>>>,
    pub(crate) divspec: Option<&'a ndarray::ArrayView2<'a, Complex<T>>>,
    pub(crate) divspec_b: Option<&'a ndarray::ArrayView2<'a, Complex<T>>>,
    pub(crate) has_vrt: bool,
    pub(crate) has_div: bool,
    pub(crate) is_grad: bool,
    pub(crate) ntrunc: usize,
    pub(crate) start: usize,
    pub(crate) tile: usize,
    pub(crate) eff_tile: usize,
    pub(crate) cols: usize,
    pub(crate) rhs_half_cols: usize,
    pub(crate) mmax: usize,
    pub(crate) imid_stride: usize,
    pub(crate) imm1_stride: usize,
    pub(crate) par_m: bool,
}

/// Scratch buffers for batched scalar synthesis (`spectogrd_computed`).
struct SynPanelScratch<T> {
    state: FixedMState,
    p_row: Vec<f64>,
    p_even_blk: Vec<T>,
    p_odd_blk: Vec<T>,
    spec_even_rhs: Vec<T>,
    spec_odd_rhs: Vec<T>,
}

type TriLoopBody<'a, T, S> = &'a (dyn Fn(&mut S, &mut (usize, &mut [T])) + Sync);
type EoLoopBody<'a, T, S> = &'a (dyn Fn(&mut S, (usize, (&mut [T], &mut [T]))) + Sync);

/// Dispatch a per-wavenumber triangular loop either in parallel or sequentially
/// without duplicating the worker closure monomorphization across both paths.
#[inline(never)]
pub(crate) fn exec_tri_m<T: Send, S>(
    par: bool,
    tri_blocks: &mut [(usize, &mut [T])],
    init: &(dyn Fn() -> S + Sync),
    body: TriLoopBody<'_, T, S>,
) {
    if par {
        par_slice_mut_init(tri_blocks, 1, init, |st, _idx, blk| body(st, blk));
    } else {
        let mut st = init();
        for blk in tri_blocks {
            body(&mut st, blk);
        }
    }
}

/// Dispatch a per-wavenumber triangular loop reusing a lock-free [`WorkerScratch`] pool across
/// repeated windows and phases without `Mutex` contention.
#[inline(never)]
pub(crate) fn exec_tri_m_pool<T: Send, S: Send>(
    par: bool,
    pool: &WorkerScratch<S>,
    tri_blocks: &mut [(usize, &mut [T])],
    init: &(dyn Fn() -> S + Sync),
    body: TriLoopBody<'_, T, S>,
) {
    if par {
        par_slice_mut_with_pool(pool, tri_blocks, 1, init, |st, _idx, blk| body(st, blk));
    } else {
        let mut st = init();
        for blk in tri_blocks {
            body(&mut st, blk);
        }
    }
}

/// Dispatch an even/odd wavenumber-chunked loop either in parallel or sequentially
/// without duplicating the worker closure monomorphization across both paths.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_eo_m<T: Send, S>(
    par: bool,
    e_buf: &mut [T],
    o_buf: &mut [T],
    e_stride: usize,
    o_stride: usize,
    mmax: usize,
    init: &(dyn Fn() -> S + Sync),
    body: EoLoopBody<'_, T, S>,
) {
    let e_active = &mut e_buf[..mmax * e_stride];
    let o_active = &mut o_buf[..mmax * o_stride];
    if par {
        par_zip2_chunks_mut_init(
            e_active,
            e_stride,
            o_active,
            o_stride,
            init,
            |st, idx, e_chunk, o_chunk| body(st, (idx, (e_chunk, o_chunk))),
        );
    } else {
        let mut st = init();
        for item in e_active
            .chunks_mut(e_stride)
            .zip(o_active.chunks_mut(o_stride))
            .enumerate()
        {
            body(&mut st, item);
        }
    }
}

/// Accumulate `dst[c] += sum_{k=0..len} P_k * f_strip[k * cols + c]` for `cols` in `{2, 4}`.
#[inline(never)]
fn dot_p_strip_accum<T: ShtFloat>(
    p_cur: &[f64],
    exps: &[i32],
    polar_end: usize,
    len: usize,
    f_strip: &[T],
    cols: usize,
    dst: &mut [f64],
) {
    let pe = polar_end.min(len);
    match cols {
        2 => {
            let (mut s0, mut s1) = (0.0_f64, 0.0_f64);
            for k in 0..pe {
                let p = xnum_to_f64(p_cur[k], exps[k]);
                let base = k * 2;
                s0 += p * f_strip[base].to_f64();
                s1 += p * f_strip[base + 1].to_f64();
            }
            for (&p, row) in p_cur[pe..len]
                .iter()
                .zip(f_strip[pe * 2..len * 2].as_chunks::<2>().0.iter())
            {
                s0 += p * row[0].to_f64();
                s1 += p * row[1].to_f64();
            }
            dst[0] += s0;
            dst[1] += s1;
        }
        4 => {
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for k in 0..pe {
                let p = xnum_to_f64(p_cur[k], exps[k]);
                let base = k * 4;
                s0 += p * f_strip[base].to_f64();
                s1 += p * f_strip[base + 1].to_f64();
                s2 += p * f_strip[base + 2].to_f64();
                s3 += p * f_strip[base + 3].to_f64();
            }
            for (&p, row) in p_cur[pe..len]
                .iter()
                .zip(f_strip[pe * 4..len * 4].as_chunks::<4>().0.iter())
            {
                s0 += p * row[0].to_f64();
                s1 += p * row[1].to_f64();
                s2 += p * row[2].to_f64();
                s3 += p * row[3].to_f64();
            }
            dst[0] += s0;
            dst[1] += s1;
            dst[2] += s2;
            dst[3] += s3;
        }
        _ => unreachable!("dot_p_strip_accum only supports cols in {{2, 4}}"),
    }
}

/// Accumulate `dst[c] += sum_k basis[k] * f_strip[k * cols + c]` for `cols` in `{2, 4}`.
#[inline(never)]
fn dot_f64_strip_accum<T: ShtFloat>(basis: &[f64], f_strip: &[T], cols: usize, dst: &mut [f64]) {
    let len = basis.len();
    match cols {
        2 => {
            let (mut s0, mut s1) = (0.0_f64, 0.0_f64);
            for (&b, row) in basis
                .iter()
                .zip(f_strip[..len * 2].as_chunks::<2>().0.iter())
            {
                s0 += b * row[0].to_f64();
                s1 += b * row[1].to_f64();
            }
            dst[0] += s0;
            dst[1] += s1;
        }
        4 => {
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (&b, row) in basis
                .iter()
                .zip(f_strip[..len * 4].as_chunks::<4>().0.iter())
            {
                s0 += b * row[0].to_f64();
                s1 += b * row[1].to_f64();
                s2 += b * row[2].to_f64();
                s3 += b * row[3].to_f64();
            }
            dst[0] += s0;
            dst[1] += s1;
            dst[2] += s2;
            dst[3] += s3;
        }
        _ => unreachable!("dot_f64_strip_accum only supports cols in {{2, 4}}"),
    }
}

/// Accumulate `acc[k * cols + c] += P_k * s[c]` across a latitude strip for `cols` in `{2, 4}`.
#[inline(never)]
fn saxpy_p_strip_f64(
    p_cur: &[f64],
    exps: &[i32],
    polar_end: usize,
    len: usize,
    s: &[f64],
    cols: usize,
    acc: &mut [f64],
) {
    let pe = polar_end.min(len);
    match cols {
        2 => {
            let (s0, s1) = (s[0], s[1]);
            for k in 0..pe {
                let p = xnum_to_f64(p_cur[k], exps[k]);
                let base = k * 2;
                acc[base] += p * s0;
                acc[base + 1] += p * s1;
            }
            for (&p, row) in p_cur[pe..len]
                .iter()
                .zip(acc[pe * 2..len * 2].as_chunks_mut::<2>().0.iter_mut())
            {
                row[0] += p * s0;
                row[1] += p * s1;
            }
        }
        4 => {
            let (s0, s1, s2, s3) = (s[0], s[1], s[2], s[3]);
            for k in 0..pe {
                let p = xnum_to_f64(p_cur[k], exps[k]);
                let base = k * 4;
                acc[base] += p * s0;
                acc[base + 1] += p * s1;
                acc[base + 2] += p * s2;
                acc[base + 3] += p * s3;
            }
            for (&p, row) in p_cur[pe..len]
                .iter()
                .zip(acc[pe * 4..len * 4].as_chunks_mut::<4>().0.iter_mut())
            {
                row[0] += p * s0;
                row[1] += p * s1;
                row[2] += p * s2;
                row[3] += p * s3;
            }
        }
        _ => unreachable!("saxpy_p_strip_f64 only supports cols in {{2, 4}}"),
    }
}

/// Accumulate `acc[k * 4 + c] += basis[k] * c4[c]` for a 4-column vector synthesis strip.
#[inline(never)]
fn saxpy_f64_4(basis: &[f64], c4: &[f64], acc: &mut [f64]) {
    let (c0, c1, c2, c3) = (c4[0], c4[1], c4[2], c4[3]);
    for (k, &b) in basis.iter().enumerate() {
        let base = k * 4;
        acc[base] += b * c0;
        acc[base + 1] += b * c1;
        acc[base + 2] += b * c2;
        acc[base + 3] += b * c3;
    }
}

/// Apply `nf` and `VectorMode` signs to a single spectral degree row.
#[inline(never)]
pub(crate) fn scale_vec_spec_row<T: ShtFloat>(
    dst_row: &mut [T],
    src_row: &[T],
    nf: T,
    mode: VectorMode,
    tile: usize,
) {
    match mode {
        VectorMode::VrtDiv => {
            for tk in 0..tile {
                dst_row[4 * tk] = -nf * src_row[4 * tk];
                dst_row[4 * tk + 1] = -nf * src_row[4 * tk + 1];
                dst_row[4 * tk + 2] = nf * src_row[4 * tk + 2];
                dst_row[4 * tk + 3] = nf * src_row[4 * tk + 3];
            }
        }
        VectorMode::DivOnly => {
            for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                *d = -nf * s;
            }
        }
        VectorMode::VrtOnly => {
            for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                *d = nf * s;
            }
        }
    }
}

/// Convert an `f64` accumulator slice into `T` compiled once per `T`.
#[inline(never)]
fn copy_real_f64<T: ShtFloat>(dst: &mut [T], src: &[f64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = T::from_real(s);
    }
}

/// Convert an `f64` basis row slice into `T` with subnormal flushing compiled once per `T`.
#[inline(never)]
fn copy_basis_f64<T: ShtFloat>(dst: &mut [T], src: &[f64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = T::from_basis_f64(s);
    }
}

/// Evaluate one latitude strip of scalar synthesis (`cols` in `{2, 4}`) in `f64` (non-generic).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn syn_strip_step_f64(
    state: &mut FixedMState,
    geom: &GeometryTrig,
    m: usize,
    ntrunc: usize,
    nlat: usize,
    is_regular: bool,
    i_start: usize,
    i_end: usize,
    len: usize,
    odd_len: usize,
    cols: usize,
    spec_m_f64: &[f64],
    e_acc: &mut [f64],
    o_acc: &mut [f64],
) {
    e_acc[..len * cols].fill(0.0);
    o_acc[..odd_len * cols].fill(0.0);
    state.init_strip(geom, m, i_start, i_end);
    for n in m..=ntrunc {
        if n > m {
            state.step_to_next(geom, m, n);
        }
        if is_regular && n == nlat - 1 && m % 2 == 1 {
            continue;
        }
        let d = n - m;
        let s = &spec_m_f64[d * cols..(d + 1) * cols];
        let polar_end = state.polar_end();
        let p_cur = state.p_cur_slice();
        let exps = state.exp_slice();
        if d % 2 == 0 {
            saxpy_p_strip_f64(p_cur, exps, polar_end, len, s, cols, e_acc);
        } else if odd_len > 0 {
            saxpy_p_strip_f64(p_cur, exps, polar_end, odd_len, s, cols, o_acc);
        }
    }
}

/// Evaluate one latitude strip of vector `u`/`v` synthesis in `f64` (non-generic).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn uv_strip_step_f64(
    state: &mut FixedMState,
    geom: &GeometryTrig,
    m: usize,
    ntrunc: usize,
    nlat: usize,
    i_start: usize,
    i_end: usize,
    imid_len: usize,
    imm1_len: usize,
    vw_coeffs: &[[f64; 8]],
    v_strip: &mut [f64; OTF_STRIP],
    w_strip: &mut [f64; OTF_STRIP],
    vwe_acc: &mut [f64],
    vwo_acc: &mut [f64],
) {
    vwe_acc[..imid_len * 4].fill(0.0);
    vwo_acc[..imm1_len * 4].fill(0.0);
    if m == 0 {
        if ntrunc >= 1 {
            state.init_strip(geom, 1, i_start, i_end);
            for (n, coeff) in vw_coeffs.iter().enumerate().take(ntrunc + 1).skip(1) {
                if n > 1 {
                    state.step_to_next(geom, 1, n);
                }
                if n == nlat - 1 {
                    continue;
                }
                state.emit_neg_p_into(&mut v_strip[..imid_len]);
                let v4 = &coeff[0..4];
                if n % 2 == 0 {
                    if imm1_len > 0 {
                        saxpy_f64_4(&v_strip[..imm1_len], v4, &mut vwo_acc[..imm1_len * 4]);
                    }
                } else {
                    saxpy_f64_4(&v_strip[..imid_len], v4, &mut vwe_acc[..imid_len * 4]);
                }
            }
        }
    } else {
        state.init_strip(geom, m, i_start, i_end);
        for n in m..=ntrunc {
            if n > m {
                state.step_to_next(geom, m, n);
            }
            if n == nlat - 1 && m % 2 == 0 {
                continue;
            }
            state.emit_vw_into(
                geom,
                m,
                n,
                &mut v_strip[..imid_len],
                &mut w_strip[..imid_len],
            );
            let d = n - m;
            let c = &vw_coeffs[d];
            if d % 2 == 0 {
                if imm1_len > 0 {
                    saxpy_f64_4(&v_strip[..imm1_len], &c[0..4], &mut vwo_acc[..imm1_len * 4]);
                }
                saxpy_f64_4(&w_strip[..imid_len], &c[4..8], &mut vwe_acc[..imid_len * 4]);
            } else {
                saxpy_f64_4(&v_strip[..imid_len], &c[0..4], &mut vwe_acc[..imid_len * 4]);
                if imm1_len > 0 {
                    saxpy_f64_4(&w_strip[..imm1_len], &c[4..8], &mut vwo_acc[..imm1_len * 4]);
                }
            }
        }
    }
}

/// Pack one parity block of regular-grid basis values into `z_blk`, run `faer_gemm`,
/// and write or accumulate the resulting rows into `tri_m`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gemm_regular_parity<T: TypedTables>(
    nrows: usize,
    row_len: usize,
    imid: usize,
    cols: usize,
    m: usize,
    parity_off: usize,
    nlat: usize,
    is_vector: bool,
    accumulate: bool,
    buf_m: &[f64],
    rhs_m: &[T],
    z_blk: &mut [T],
    gemm_tmp: &mut [T],
    tri_m: &mut [T],
) {
    if nrows == 0 {
        return;
    }
    if row_len == 0 {
        if !accumulate {
            for r in 0..nrows {
                tri_m[(2 * r + parity_off) * cols..(2 * r + parity_off + 1) * cols].fill(T::ZERO);
            }
        }
        return;
    }
    for r in 0..nrows {
        let n = m + parity_off + 2 * r;
        let dst = &mut z_blk[r * row_len..(r + 1) * row_len];
        let excluded = if is_vector {
            n == 0 || (n == nlat - 1 && m % 2 == 0)
        } else {
            n == nlat - 1 && m % 2 == 1
        };
        if excluded {
            dst.fill(T::ZERO);
        } else {
            let src = &buf_m[n * imid..n * imid + row_len];
            copy_basis_f64(dst, src);
        }
    }
    T::faer_gemm(
        gemm_tmp,
        nrows,
        cols,
        Accum::Replace,
        z_blk,
        nrows,
        row_len,
        true,
        rhs_m,
        row_len,
        cols,
    );
    for r in 0..nrows {
        let dst_row = &mut tri_m[(2 * r + parity_off) * cols..(2 * r + parity_off + 1) * cols];
        let src_row = &gemm_tmp[r * cols..(r + 1) * cols];
        if accumulate {
            for (d, &a) in dst_row.iter_mut().zip(src_row.iter()) {
                *d += a;
            }
        } else {
            dst_row.copy_from_slice(src_row);
        }
    }
}

/// Extract `(bre, bim, ncre, ncim)` in `T` for field `start + tk` at `(m, nm)`.
#[inline(never)]
fn uv_coeff_pair<T: ShtFloat>(
    ctx: &UvSpecCtx<'_, T>,
    tk: usize,
    m: usize,
    nm: usize,
    nf: T,
) -> (T, T, T, T) {
    let (bre, bim) = if let Some(div) = ctx.divspec {
        let d = div[[ctx.start + tk, nm]];
        let s = if ctx.is_grad { nf } else { -nf };
        (s * d.re, if m == 0 { T::ZERO } else { s * d.im })
    } else {
        (T::ZERO, T::ZERO)
    };
    let (ncre, ncim) = if let Some(vrt) = ctx.vrtspec {
        let v = vrt[[ctx.start + tk, nm]];
        (-nf * v.re, if m == 0 { T::ZERO } else { -nf * v.im })
    } else {
        (T::ZERO, T::ZERO)
    };
    (bre, bim, ncre, ncim)
}

/// Pack one `(m, n)` RHS row for `getuv_computed` panel GEMMs across all three `(has_div, has_vrt)` modes.
#[inline(never)]
fn pack_uv_rhs_row<T: ShtFloat>(
    ctx: &UvSpecCtx<'_, T>,
    vr_dst: &mut [T],
    wr_dst: &mut [T],
    m: usize,
    nm: usize,
    nf: T,
) {
    match (ctx.has_div, ctx.has_vrt) {
        (true, true) => {
            for tk in 0..ctx.tile {
                let (bre, bim, ncre, ncim) = uv_coeff_pair(ctx, tk, m, nm, nf);
                vr_dst[2 * tk] = bre;
                vr_dst[2 * tk + 1] = bim;
                vr_dst[ctx.rhs_half_cols + 2 * tk] = ncre;
                vr_dst[ctx.rhs_half_cols + 2 * tk + 1] = ncim;
                wr_dst[2 * tk] = ncim;
                wr_dst[2 * tk + 1] = -ncre;
                wr_dst[ctx.rhs_half_cols + 2 * tk] = -bim;
                wr_dst[ctx.rhs_half_cols + 2 * tk + 1] = bre;
            }
        }
        (true, false) => {
            for tk in 0..ctx.tile {
                let (bre, bim, _, _) = uv_coeff_pair(ctx, tk, m, nm, nf);
                vr_dst[2 * tk] = bre;
                vr_dst[2 * tk + 1] = bim;
                wr_dst[2 * tk] = -bim;
                wr_dst[2 * tk + 1] = bre;
                if let Some(sb) = ctx.divspec_b {
                    let db = sb[[ctx.start + tk, nm]];
                    let bre_b = nf * db.re;
                    let bim_b = if m == 0 { T::ZERO } else { nf * db.im };
                    let idx = ctx.tile + tk;
                    vr_dst[2 * idx] = bre_b;
                    vr_dst[2 * idx + 1] = bim_b;
                    wr_dst[2 * idx] = -bim_b;
                    wr_dst[2 * idx + 1] = bre_b;
                }
            }
        }
        (false, true) => {
            for tk in 0..ctx.tile {
                let (_, _, ncre, ncim) = uv_coeff_pair(ctx, tk, m, nm, nf);
                vr_dst[2 * tk] = ncre;
                vr_dst[2 * tk + 1] = ncim;
                wr_dst[2 * tk] = ncim;
                wr_dst[2 * tk + 1] = -ncre;
            }
        }
        (false, false) => unreachable!(),
    }
}

/// Flush one `NB`-degree micro-panel (even or odd parity) into `(vwe_dst, vwo_dst)`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn flush_uv_panel<T: TypedTables>(
    ctx: &UvSpecCtx<'_, T>,
    imid: usize,
    imm1: usize,
    is_even: bool,
    m: usize,
    cnt: usize,
    v_blk: &[T],
    w_blk: &[T],
    vr_blk: &[T],
    wr_blk: &[T],
    vwe_dst: &mut [T],
    vwo_dst: &mut [T],
) {
    if cnt == 0 {
        return;
    }
    let (v_rows, v_dst, w_rows, w_dst) = if is_even {
        (imm1, vwo_dst, imid, vwe_dst)
    } else {
        (imid, vwe_dst, imm1, vwo_dst)
    };
    match (ctx.has_div, ctx.has_vrt) {
        (true, true) => {
            if v_rows > 0 {
                T::faer_gemm(
                    v_dst,
                    v_rows,
                    ctx.cols,
                    Accum::Add,
                    v_blk,
                    v_rows,
                    cnt,
                    false,
                    vr_blk,
                    cnt,
                    ctx.cols,
                );
            }
            if m > 0 && w_rows > 0 {
                T::faer_gemm(
                    w_dst,
                    w_rows,
                    ctx.cols,
                    Accum::Add,
                    w_blk,
                    w_rows,
                    cnt,
                    false,
                    wr_blk,
                    cnt,
                    ctx.cols,
                );
            }
        }
        (true, false) => {
            if v_rows > 0 {
                T::faer_gemm_dst_subcols(
                    v_dst,
                    v_rows,
                    ctx.cols,
                    0,
                    Accum::Add,
                    v_blk,
                    cnt,
                    vr_blk,
                    ctx.rhs_half_cols,
                );
            }
            if m > 0 && w_rows > 0 {
                T::faer_gemm_dst_subcols(
                    w_dst,
                    w_rows,
                    ctx.cols,
                    ctx.rhs_half_cols,
                    Accum::Add,
                    w_blk,
                    cnt,
                    wr_blk,
                    ctx.rhs_half_cols,
                );
            }
        }
        (false, true) => {
            if v_rows > 0 {
                T::faer_gemm_dst_subcols(
                    v_dst,
                    v_rows,
                    ctx.cols,
                    ctx.rhs_half_cols,
                    Accum::Add,
                    v_blk,
                    cnt,
                    vr_blk,
                    ctx.rhs_half_cols,
                );
            }
            if m > 0 && w_rows > 0 {
                T::faer_gemm_dst_subcols(
                    w_dst,
                    w_rows,
                    ctx.cols,
                    0,
                    Accum::Add,
                    w_blk,
                    cnt,
                    wr_blk,
                    ctx.rhs_half_cols,
                );
            }
        }
        (false, false) => unreachable!(),
    }
}

impl FullGridEngine {
    /// On-the-fly scalar spherical harmonic analysis (Step 3, Gaussian grid).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grdtospec_computed<T: TypedTables>(
        &self,
        tables: &ParityHarmonicTables<T>,
        f_even: &[T],
        f_odd: &[T],
        fe_m_stride: usize,
        fo_m_stride: usize,
        _mmax: usize,
        ntrunc: usize,
        cols: usize,
        par_m: bool,
        tri_blocks: &mut [(usize, &mut [T])],
    ) {
        let imid = tables.imid;
        let imm1 = tables.imm1;

        if self.gridtype != GridType::Gaussian {
            return;
        }
        {
            if cols <= 4 {
                let max_d = ntrunc + 1;
                let run_otf_strip_m =
                    |(state, acc): &mut (FixedMState, Vec<f64>),
                     (m, tri_m): &mut (usize, &mut [T])| {
                        let m = *m;
                        let d_count = ntrunc + 1 - m;
                        let acc_len = d_count * cols;
                        acc[..acc_len].fill(0.0_f64);
                        let fe_m = &f_even[m * fe_m_stride..m * fe_m_stride + imid * cols];
                        let fo_m = &f_odd[m * fo_m_stride..m * fo_m_stride + imm1 * cols];
                        for i_start in (0..imid).step_by(OTF_STRIP) {
                            let i_end = (i_start + OTF_STRIP).min(imid);
                            let len = i_end - i_start;
                            let odd_len = i_end.min(imm1).saturating_sub(i_start);
                            state.init_strip(&tables.geom, m, i_start, i_end);
                            for n in m..=ntrunc {
                                if n > m {
                                    state.step_to_next(&tables.geom, m, n);
                                }
                                let d = n - m;
                                let polar_end = state.polar_end();
                                let p_cur = state.p_cur_slice();
                                let exps = state.exp_slice();
                                if d % 2 == 0 {
                                    dot_p_strip_accum(
                                        p_cur,
                                        exps,
                                        polar_end,
                                        len,
                                        &fe_m[i_start * cols..i_end * cols],
                                        cols,
                                        &mut acc[d * cols..(d + 1) * cols],
                                    );
                                } else if odd_len > 0 {
                                    dot_p_strip_accum(
                                        p_cur,
                                        exps,
                                        polar_end,
                                        odd_len,
                                        &fo_m[i_start * cols..(i_start + odd_len) * cols],
                                        cols,
                                        &mut acc[d * cols..(d + 1) * cols],
                                    );
                                }
                            }
                        }
                        copy_real_f64(&mut tri_m[..acc_len], &acc[..acc_len]);
                    };
                exec_tri_m(
                    par_m,
                    tri_blocks,
                    &|| (FixedMState::new(OTF_STRIP), vec![0.0_f64; max_d * cols]),
                    &run_otf_strip_m,
                );
            } else {
                let flush_scalar_panel =
                    |cnt: usize,
                     r0: usize,
                     stride_k: usize,
                     parity_off: usize,
                     p_blk: &[T],
                     f_m: &[T],
                     gemm_tmp: &mut [T],
                     tri_m: &mut [T]| {
                        if cnt > 0 && stride_k > 0 {
                            T::faer_gemm(
                                gemm_tmp,
                                cnt,
                                cols,
                                Accum::Replace,
                                p_blk,
                                cnt,
                                stride_k,
                                true,
                                f_m,
                                stride_k,
                                cols,
                            );
                            for rr in 0..cnt {
                                let r = r0 + rr;
                                tri_m[(2 * r + parity_off) * cols..(2 * r + parity_off + 1) * cols]
                                    .copy_from_slice(&gemm_tmp[rr * cols..(rr + 1) * cols]);
                            }
                        }
                    };
                let run_otf_panel_m =
                    |(state, p_row, p_even_blk, p_odd_blk, gemm_tmp): &mut (
                        FixedMState,
                        Vec<f64>,
                        Vec<T>,
                        Vec<T>,
                        Vec<T>,
                    ),
                     (m, tri_m): &mut (usize, &mut [T])| {
                        let m = *m;
                        let fe_m = &f_even[m * fe_m_stride..m * fe_m_stride + imid * cols];
                        let fo_m = &f_odd[m * fo_m_stride..m * fo_m_stride + imm1 * cols];
                        state.init_strip(&tables.geom, m, 0, imid);
                        let mut even_cnt = 0usize;
                        let mut even_r0 = 0usize;
                        let mut odd_cnt = 0usize;
                        let mut odd_r0 = 0usize;
                        for n in m..=ntrunc {
                            if n > m {
                                state.step_to_next(&tables.geom, m, n);
                            }
                            state.emit_p_into(p_row);
                            if (n - m) % 2 == 0 {
                                let dst = &mut p_even_blk[even_cnt * imid..(even_cnt + 1) * imid];
                                copy_basis_f64(dst, p_row);
                                even_cnt += 1;
                                if even_cnt == OTF_PANEL_NB {
                                    flush_scalar_panel(
                                        even_cnt, even_r0, imid, 0, p_even_blk, fe_m, gemm_tmp,
                                        tri_m,
                                    );
                                    even_r0 += even_cnt;
                                    even_cnt = 0;
                                }
                            } else {
                                let dst = &mut p_odd_blk[odd_cnt * imm1..(odd_cnt + 1) * imm1];
                                copy_basis_f64(dst, &p_row[..imm1]);
                                odd_cnt += 1;
                                if odd_cnt == OTF_PANEL_NB {
                                    flush_scalar_panel(
                                        odd_cnt, odd_r0, imm1, 1, p_odd_blk, fo_m, gemm_tmp, tri_m,
                                    );
                                    odd_r0 += odd_cnt;
                                    odd_cnt = 0;
                                }
                            }
                        }
                        flush_scalar_panel(
                            even_cnt, even_r0, imid, 0, p_even_blk, fe_m, gemm_tmp, tri_m,
                        );
                        flush_scalar_panel(
                            odd_cnt, odd_r0, imm1, 1, p_odd_blk, fo_m, gemm_tmp, tri_m,
                        );
                    };
                let init_panel_scratch = || {
                    (
                        FixedMState::new(imid),
                        vec![0.0_f64; imid],
                        vec![T::ZERO; OTF_PANEL_NB * imid],
                        vec![T::ZERO; OTF_PANEL_NB * imm1],
                        vec![T::ZERO; OTF_PANEL_NB * cols],
                    )
                };
                exec_tri_m(par_m, tri_blocks, &init_panel_scratch, &run_otf_panel_m);
            }
        }
    }

    /// Dedicated regular-grid on-the-fly scalar analysis with inverted loop nesting:
    /// streams the Clenshaw-Curtis basis once across all `nt` fields and reuses per-worker GEMM scratch.
    #[inline(never)]
    pub(crate) fn grdtospec_regular_computed<T: TypedTables>(
        &self,
        tables: &ParityHarmonicTables<T>,
        grid: &ndarray::ArrayView3<'_, T>,
        out_spec: &mut [Complex<T>],
        ntrunc: usize,
        south_to_north: bool,
    ) -> Result<(), String> {
        let nt = grid.shape()[0];
        let nmdim = crate::spectral::nmdim_from_ntrunc(ntrunc);
        let imid = tables.imid;
        let imm1 = tables.imm1;
        let mmax = tables.mmax_scalar.min(ntrunc + 1);
        if nt == 0 || mmax == 0 {
            return Ok(());
        }

        let nlat = self.nlat;
        let nlon = self.nlon;
        let has_nyquist = nlon % 2 == 0 && (nlon / 2) < mmax;
        let inv_nlon = T::from_real(1.0 / (nlon as f64));
        let weights_scale = &tables.weights_div_nlon;

        let fft_pair = self.fft::<T>().get_or_plan(nlon);
        let r2c = fft_pair.r2c.as_ref();
        let scratch_len = r2c.get_scratch_len();

        let window_m = regular_window_m(ntrunc, imid);
        let max_win_m = window_m.max(2) + (window_m.max(2) % 2);
        let max_rows_even = rows_even_for_m(0, ntrunc).max(1);

        let budget = regular_fourier_budget_bytes();
        let compact_fourier_bytes = nt
            .saturating_mul((imid + imm1).saturating_mul(mmax))
            .saturating_mul(2 * T::BYTES);
        let win_per_field_bytes =
            (2 * max_win_m * (imid + imm1) + 2 * max_win_m * (ntrunc + 1)) * T::BYTES;
        let precompute_fourier =
            compact_fourier_bytes.saturating_add(win_per_field_bytes) <= budget;

        let max_win_tile = if precompute_fourier {
            let rem = budget.saturating_sub(compact_fourier_bytes);
            (rem / win_per_field_bytes.max(1))
                .clamp(1, MAX_TILE_SIZE)
                .min(nt)
        } else {
            let tiled_win_per_field =
                win_per_field_bytes + 2 * max_win_m * (imid + imm1) * T::BYTES;
            compute_tile_size(tiled_win_per_field, nt)
        };

        let mut fft_even_all = if precompute_fourier {
            vec![T::complex_zero(); nt * imid * mmax]
        } else {
            Vec::new()
        };
        let mut fft_odd_all = if precompute_fourier {
            vec![T::complex_zero(); nt * imm1 * mmax]
        } else {
            Vec::new()
        };

        if precompute_fourier {
            fold_fft_scalar_tile(
                r2c,
                scratch_len,
                grid,
                0,
                nt,
                nlat,
                nlon,
                imid,
                imm1,
                0,
                mmax,
                has_nyquist,
                south_to_north,
                false,
                inv_nlon,
                weights_scale,
                &mut fft_even_all,
                &mut fft_odd_all,
            )?;
        }

        let max_cols = 2 * max_win_tile;
        // padded_stride(s) adds at most 8, so s + 8 upper-bounds any partial-tile padded stride.
        let max_fe_stride = imid * max_cols + 8;
        let max_fo_stride = imm1 * max_cols + 8;
        let max_win_tri_len = max_win_m * (ntrunc + 1);

        let mut f_even_win = vec![T::ZERO; max_win_m * max_fe_stride];
        let mut f_odd_win = vec![T::ZERO; max_win_m * max_fo_stride];
        let mut spec_win = vec![T::ZERO; max_win_tri_len * max_cols];
        let mut fft_even_win = if precompute_fourier {
            Vec::new()
        } else {
            vec![T::complex_zero(); max_win_tile * imid * max_win_m]
        };
        let mut fft_odd_win = if precompute_fourier {
            Vec::new()
        } else {
            vec![T::complex_zero(); max_win_tile * imm1 * max_win_m]
        };
        let scratch_pool: WorkerScratch<(Vec<T>, Vec<T>)> = WorkerScratch::new(active_threads());
        let mut first_err: Option<String> = None;

        #[cfg(test)]
        REGULAR_SCALAR_STREAM_CALLS.with(|c| c.set(c.get() + 1));

        stream_regular_scalar_z_windowed(
            nlat,
            ntrunc,
            mmax,
            &tables.colats_nh,
            window_m,
            |m_start, m_end, n_stride, z_buf| {
                if first_err.is_some() || m_start >= m_end {
                    return;
                }
                let w_m = m_end - m_start;
                let m_win_base = spectral_offset(m_start, ntrunc);
                let win_tri_len = spectral_offset(m_end, ntrunc) - m_win_base;

                let mut start = 0usize;
                while start < nt {
                    let tile = (nt - start).min(max_win_tile);
                    let cols = 2 * tile;
                    let fe_m_stride = padded_stride(imid * cols);
                    let fo_m_stride = padded_stride(imm1 * cols);
                    let par_m = w_m >= 2 && mmax * imid * cols >= PAR_WORK_THRESHOLD;

                    if !precompute_fourier {
                        if let Err(err) = fold_fft_scalar_tile(
                            r2c,
                            scratch_len,
                            grid,
                            start,
                            tile,
                            nlat,
                            nlon,
                            imid,
                            imm1,
                            m_start,
                            m_end,
                            has_nyquist,
                            south_to_north,
                            false,
                            inv_nlon,
                            weights_scale,
                            &mut fft_even_win,
                            &mut fft_odd_win,
                        ) {
                            first_err = Some(err);
                            return;
                        }
                    }

                    let (src_even, src_odd, field_off, src_m_stride, src_m_off) =
                        if precompute_fourier {
                            (
                                fft_even_all.as_slice(),
                                fft_odd_all.as_slice(),
                                start,
                                mmax,
                                m_start,
                            )
                        } else {
                            (fft_even_win.as_slice(), fft_odd_win.as_slice(), 0, w_m, 0)
                        };

                    let pack_win_m = |(dm, (fe_m, fo_m)): (usize, (&mut [T], &mut [T]))| {
                        let m_idx = src_m_off + dm;
                        for i in 0..imid {
                            for tk in 0..tile {
                                let c =
                                    src_even[((field_off + tk) * imid + i) * src_m_stride + m_idx];
                                let dst_idx = i * cols + 2 * tk;
                                fe_m[dst_idx] = c.re;
                                fe_m[dst_idx + 1] = c.im;
                            }
                        }
                        for i in 0..imm1 {
                            for tk in 0..tile {
                                let c =
                                    src_odd[((field_off + tk) * imm1 + i) * src_m_stride + m_idx];
                                let dst_idx = i * cols + 2 * tk;
                                fo_m[dst_idx] = c.re;
                                fo_m[dst_idx + 1] = c.im;
                            }
                        }
                    };
                    if par_m {
                        par_zip2_chunks_mut(
                            &mut f_even_win[..w_m * fe_m_stride],
                            fe_m_stride,
                            &mut f_odd_win[..w_m * fo_m_stride],
                            fo_m_stride,
                            |idx, fe_m, fo_m| pack_win_m((idx, (fe_m, fo_m))),
                        );
                    } else {
                        f_even_win[..w_m * fe_m_stride]
                            .chunks_mut(fe_m_stride)
                            .zip(f_odd_win[..w_m * fo_m_stride].chunks_mut(fo_m_stride))
                            .enumerate()
                            .for_each(pack_win_m);
                    }

                    let mut tri_win = split_window_triangular_mut(
                        &mut spec_win[..win_tri_len * cols],
                        m_start,
                        m_end,
                        ntrunc,
                        cols,
                    );
                    let run_win_m =
                        |(z_blk, gemm_tmp): &mut (Vec<T>, Vec<T>),
                         (m, tri_m): &mut (usize, &mut [T])| {
                            let m = *m;
                            let dm = m - m_start;
                            let buf_m = &z_buf[dm * n_stride * imid..];
                            let ne = rows_even_for_m(m, ntrunc);
                            let fe_m =
                                &f_even_win[dm * fe_m_stride..dm * fe_m_stride + imid * cols];
                            gemm_regular_parity(
                                ne, imid, imid, cols, m, 0, nlat, false, false, buf_m, fe_m, z_blk,
                                gemm_tmp, tri_m,
                            );
                            let no = rows_odd_for_m(m, ntrunc);
                            let fo_m = &f_odd_win[dm * fo_m_stride..dm * fo_m_stride + imm1 * cols];
                            gemm_regular_parity(
                                no, imm1, imid, cols, m, 1, nlat, false, false, buf_m, fo_m, z_blk,
                                gemm_tmp, tri_m,
                            );
                        };
                    exec_tri_m_pool(
                        par_m,
                        &scratch_pool,
                        &mut tri_win,
                        &|| {
                            (
                                vec![T::ZERO; max_rows_even * imid],
                                vec![T::ZERO; max_rows_even * max_cols],
                            )
                        },
                        &run_win_m,
                    );

                    let out_slice = &mut out_spec[start * nmdim..(start + tile) * nmdim];
                    let scatter_win = |(tk, out_row): (usize, &mut [Complex<T>])| {
                        let dst = &mut out_row[m_win_base..m_win_base + win_tri_len];
                        for (local_nm, out_c) in dst.iter_mut().enumerate() {
                            let idx = local_nm * cols + 2 * tk;
                            *out_c = Complex::new(spec_win[idx], spec_win[idx + 1]);
                        }
                    };
                    if tile >= 2 && tile * win_tri_len >= PAR_WORK_THRESHOLD {
                        par_chunks_mut(out_slice, nmdim, |tk, row| scatter_win((tk, row)));
                    } else {
                        out_slice
                            .chunks_mut(nmdim)
                            .enumerate()
                            .for_each(scatter_win);
                    }

                    start += tile;
                }
            },
        );

        if let Some(err) = first_err {
            return Err(err);
        }
        let m_active_len = if mmax == 0 {
            0
        } else {
            spectral_offset(mmax, ntrunc)
        };
        if m_active_len < nmdim {
            for out_row in out_spec[..nt * nmdim].chunks_mut(nmdim) {
                out_row[m_active_len..nmdim].fill(T::complex_zero());
            }
        }
        Ok(())
    }

    /// On-the-fly scalar spherical harmonic synthesis (Steps 1 & 2).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spectogrd_computed<T: TypedTables>(
        &self,
        tables: &ParityHarmonicTables<T>,
        spec_a: &ndarray::ArrayView2<'_, Complex<T>>,
        spec_b: Option<&ndarray::ArrayView2<'_, Complex<T>>>,
        start: usize,
        tile: usize,
        ntrunc: usize,
        mmax: usize,
        cols: usize,
        fe_m_stride: usize,
        fo_m_stride: usize,
        has_nyquist: bool,
        par_m: bool,
        f_even: &mut [T],
        f_odd: &mut [T],
    ) {
        let imid = tables.imid;
        let imm1 = tables.imm1;
        let nlat = self.nlat;
        let nlon = self.nlon;
        let is_regular = self.gridtype == GridType::Regular;

        if cols <= 4 {
            let max_d = ntrunc + 1;
            let do_syn_strip_m =
                |(state, spec_m_f64): &mut (FixedMState, Vec<f64>),
                 (m, (fe_m, fo_m)): (usize, (&mut [T], &mut [T]))| {
                    let m_base = spectral_offset(m, ntrunc);
                    let nyq_scale = if has_nyquist && m == nlon / 2 {
                        2.0
                    } else {
                        1.0
                    };
                    let zero_im = m == 0 || (has_nyquist && m == nlon / 2);
                    let d_count = ntrunc + 1 - m;
                    for d in 0..d_count {
                        let nm = m_base + d;
                        let dst_row = &mut spec_m_f64[d * cols..(d + 1) * cols];
                        for tk in 0..tile {
                            let ca = spec_a[[start + tk, nm]];
                            dst_row[2 * tk] = ca.re.to_f64() * nyq_scale;
                            dst_row[2 * tk + 1] = if zero_im { 0.0 } else { ca.im.to_f64() };
                            if let Some(sb) = spec_b {
                                let cb = sb[[start + tk, nm]];
                                let idx = tile + tk;
                                dst_row[2 * idx] = cb.re.to_f64() * nyq_scale;
                                dst_row[2 * idx + 1] = if zero_im { 0.0 } else { cb.im.to_f64() };
                            }
                        }
                    }
                    let mut e_acc = [0.0_f64; OTF_STRIP * 4];
                    let mut o_acc = [0.0_f64; OTF_STRIP * 4];
                    for i_start in (0..imid).step_by(OTF_STRIP) {
                        let i_end = (i_start + OTF_STRIP).min(imid);
                        let len = i_end - i_start;
                        let odd_len = i_end.min(imm1).saturating_sub(i_start);
                        syn_strip_step_f64(
                            state,
                            &tables.geom,
                            m,
                            ntrunc,
                            nlat,
                            is_regular,
                            i_start,
                            i_end,
                            len,
                            odd_len,
                            cols,
                            spec_m_f64,
                            &mut e_acc,
                            &mut o_acc,
                        );
                        copy_real_f64(
                            &mut fe_m[i_start * cols..i_end * cols],
                            &e_acc[..len * cols],
                        );
                        if odd_len > 0 {
                            copy_real_f64(
                                &mut fo_m[i_start * cols..(i_start + odd_len) * cols],
                                &o_acc[..odd_len * cols],
                            );
                        }
                    }
                };
            exec_eo_m(
                par_m,
                f_even,
                f_odd,
                fe_m_stride,
                fo_m_stride,
                mmax,
                &|| (FixedMState::new(OTF_STRIP), vec![0.0_f64; max_d * cols]),
                &do_syn_strip_m,
            );
        } else {
            let flush_syn_panel = |cnt: usize,
                                   first: &mut bool,
                                   stride_k: usize,
                                   f_m: &mut [T],
                                   p_blk: &[T],
                                   spec_rhs: &[T]| {
                if cnt == 0 {
                    return;
                }
                let accum = if *first { Accum::Replace } else { Accum::Add };
                *first = false;
                if stride_k > 0 {
                    T::faer_gemm(
                        f_m, stride_k, cols, accum, p_blk, stride_k, cnt, false, spec_rhs, cnt,
                        cols,
                    );
                }
            };
            let do_syn_panel_m =
                |scratch: &mut SynPanelScratch<T>,
                 (m, (fe_m, fo_m)): (usize, (&mut [T], &mut [T]))| {
                    let SynPanelScratch {
                        state,
                        p_row,
                        p_even_blk,
                        p_odd_blk,
                        spec_even_rhs,
                        spec_odd_rhs,
                    } = scratch;
                    let m_base = spectral_offset(m, ntrunc);
                    let nyq_scale = if has_nyquist && m == nlon / 2 {
                        T::TWO
                    } else {
                        T::ONE
                    };
                    let zero_im = m == 0 || (has_nyquist && m == nlon / 2);
                    state.init_strip(&tables.geom, m, 0, imid);
                    let mut even_cnt = 0usize;
                    let mut even_first = true;
                    let mut odd_cnt = 0usize;
                    let mut odd_first = true;

                    for n in m..=ntrunc {
                        if n > m {
                            state.step_to_next(&tables.geom, m, n);
                        }
                        if is_regular && n == nlat - 1 && m % 2 == 1 {
                            continue;
                        }
                        state.emit_p_into(p_row);
                        let nm = m_base + (n - m);
                        if (n - m) % 2 == 0 {
                            let p_dst = &mut p_even_blk[even_cnt * imid..(even_cnt + 1) * imid];
                            copy_basis_f64(p_dst, p_row);
                            let s_dst = &mut spec_even_rhs[even_cnt * cols..(even_cnt + 1) * cols];
                            for tk in 0..tile {
                                let ca = spec_a[[start + tk, nm]];
                                s_dst[2 * tk] = ca.re * nyq_scale;
                                s_dst[2 * tk + 1] = if zero_im { T::ZERO } else { ca.im };
                                if let Some(sb) = spec_b {
                                    let cb = sb[[start + tk, nm]];
                                    let idx = tile + tk;
                                    s_dst[2 * idx] = cb.re * nyq_scale;
                                    s_dst[2 * idx + 1] = if zero_im { T::ZERO } else { cb.im };
                                }
                            }
                            even_cnt += 1;
                            if even_cnt == OTF_PANEL_NB {
                                flush_syn_panel(
                                    even_cnt,
                                    &mut even_first,
                                    imid,
                                    fe_m,
                                    p_even_blk,
                                    spec_even_rhs,
                                );
                                even_cnt = 0;
                            }
                        } else {
                            let p_dst = &mut p_odd_blk[odd_cnt * imm1..(odd_cnt + 1) * imm1];
                            copy_basis_f64(p_dst, &p_row[..imm1]);
                            let s_dst = &mut spec_odd_rhs[odd_cnt * cols..(odd_cnt + 1) * cols];
                            for tk in 0..tile {
                                let ca = spec_a[[start + tk, nm]];
                                s_dst[2 * tk] = ca.re * nyq_scale;
                                s_dst[2 * tk + 1] = if zero_im { T::ZERO } else { ca.im };
                                if let Some(sb) = spec_b {
                                    let cb = sb[[start + tk, nm]];
                                    let idx = tile + tk;
                                    s_dst[2 * idx] = cb.re * nyq_scale;
                                    s_dst[2 * idx + 1] = if zero_im { T::ZERO } else { cb.im };
                                }
                            }
                            odd_cnt += 1;
                            if odd_cnt == OTF_PANEL_NB {
                                flush_syn_panel(
                                    odd_cnt,
                                    &mut odd_first,
                                    imm1,
                                    fo_m,
                                    p_odd_blk,
                                    spec_odd_rhs,
                                );
                                odd_cnt = 0;
                            }
                        }
                    }
                    flush_syn_panel(
                        even_cnt,
                        &mut even_first,
                        imid,
                        fe_m,
                        p_even_blk,
                        spec_even_rhs,
                    );
                    if even_first {
                        fe_m[..imid * cols].fill(T::ZERO);
                    }
                    flush_syn_panel(odd_cnt, &mut odd_first, imm1, fo_m, p_odd_blk, spec_odd_rhs);
                    if odd_first {
                        fo_m[..imm1 * cols].fill(T::ZERO);
                    }
                };
            let init_syn_panel = || SynPanelScratch {
                state: FixedMState::new(imid),
                p_row: vec![0.0_f64; imid],
                p_even_blk: vec![T::ZERO; OTF_PANEL_NB * imid],
                p_odd_blk: vec![T::ZERO; OTF_PANEL_NB * imm1],
                spec_even_rhs: vec![T::ZERO; OTF_PANEL_NB * cols],
                spec_odd_rhs: vec![T::ZERO; OTF_PANEL_NB * cols],
            };
            exec_eo_m(
                par_m,
                f_even,
                f_odd,
                fe_m_stride,
                fo_m_stride,
                mmax,
                &init_syn_panel,
                &do_syn_panel_m,
            );
        }
    }

    /// On-the-fly vector spherical harmonic analysis (Step 3, Gaussian grid).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn getvrtdivspec_computed<T: TypedTables>(
        &self,
        tables: &ParityHarmonicTables<T>,
        rhs_zv_even: &[T],
        rhs_zw_even: &[T],
        rhs_zv_odd: &[T],
        rhs_zw_odd: &[T],
        imm1_stride: usize,
        imid_stride: usize,
        _mmax: usize,
        ntrunc: usize,
        tile: usize,
        cols: usize,
        mode: VectorMode,
        n_factors: &[T],
        par_m: bool,
        tri_blocks: &mut [(usize, &mut [T])],
    ) {
        let imid = tables.imid;
        let imm1 = tables.imm1;
        let nlat = self.nlat;

        if self.gridtype != GridType::Gaussian {
            return;
        }
        {
            if cols <= 4 {
                let max_d = ntrunc + 1;
                let run_vec_strip_m =
                    |(state, acc): &mut (FixedMState, Vec<f64>),
                     (m, tri_m): &mut (usize, &mut [T])| {
                        let m = *m;
                        let d_count = ntrunc + 1 - m;
                        let acc_len = d_count * cols;
                        acc[..acc_len].fill(0.0_f64);
                        let zve_m = &rhs_zv_even[m * imm1_stride..m * imm1_stride + imm1 * cols];
                        let zwe_m = &rhs_zw_even[m * imid_stride..m * imid_stride + imid * cols];
                        let zvo_m = &rhs_zv_odd[m * imid_stride..m * imid_stride + imid * cols];
                        let zwo_m = &rhs_zw_odd[m * imm1_stride..m * imm1_stride + imm1 * cols];
                        let mut v_strip = [0.0_f64; OTF_STRIP];
                        let mut w_strip = [0.0_f64; OTF_STRIP];

                        for i_start in (0..imid).step_by(OTF_STRIP) {
                            let i_end = (i_start + OTF_STRIP).min(imid);
                            let imid_len = i_end - i_start;
                            let imm1_len = i_end.min(imm1).saturating_sub(i_start);
                            if m == 0 {
                                if ntrunc < 1 {
                                    continue;
                                }
                                state.init_strip(&tables.geom, 1, i_start, i_end);
                                for n in 1..=ntrunc {
                                    if n > 1 {
                                        state.step_to_next(&tables.geom, 1, n);
                                    }
                                    if n == nlat - 1 {
                                        continue;
                                    }
                                    state.emit_neg_p_into(&mut v_strip[..imid_len]);
                                    if n % 2 == 0 {
                                        if imm1_len > 0 {
                                            dot_f64_strip_accum(
                                                &v_strip[..imm1_len],
                                                &zve_m[i_start * cols..(i_start + imm1_len) * cols],
                                                cols,
                                                &mut acc[n * cols..(n + 1) * cols],
                                            );
                                        }
                                    } else {
                                        dot_f64_strip_accum(
                                            &v_strip[..imid_len],
                                            &zvo_m[i_start * cols..i_end * cols],
                                            cols,
                                            &mut acc[n * cols..(n + 1) * cols],
                                        );
                                    }
                                }
                            } else {
                                state.init_strip(&tables.geom, m, i_start, i_end);
                                for n in m..=ntrunc {
                                    if n > m {
                                        state.step_to_next(&tables.geom, m, n);
                                    }
                                    if n == nlat - 1 && m % 2 == 0 {
                                        continue;
                                    }
                                    state.emit_vw_into(
                                        &tables.geom,
                                        m,
                                        n,
                                        &mut v_strip[..imid_len],
                                        &mut w_strip[..imid_len],
                                    );
                                    let d = n - m;
                                    if d % 2 == 0 {
                                        if imm1_len > 0 {
                                            dot_f64_strip_accum(
                                                &v_strip[..imm1_len],
                                                &zve_m[i_start * cols..(i_start + imm1_len) * cols],
                                                cols,
                                                &mut acc[d * cols..(d + 1) * cols],
                                            );
                                        }
                                        dot_f64_strip_accum(
                                            &w_strip[..imid_len],
                                            &zwe_m[i_start * cols..i_end * cols],
                                            cols,
                                            &mut acc[d * cols..(d + 1) * cols],
                                        );
                                    } else {
                                        dot_f64_strip_accum(
                                            &v_strip[..imid_len],
                                            &zvo_m[i_start * cols..i_end * cols],
                                            cols,
                                            &mut acc[d * cols..(d + 1) * cols],
                                        );
                                        if imm1_len > 0 {
                                            dot_f64_strip_accum(
                                                &w_strip[..imm1_len],
                                                &zwo_m[i_start * cols..(i_start + imm1_len) * cols],
                                                cols,
                                                &mut acc[d * cols..(d + 1) * cols],
                                            );
                                        }
                                    }
                                }
                            }
                        }

                        let mut tmp_row = [T::ZERO; 4];
                        for d in 0..d_count {
                            let n = m + d;
                            let dst_row = &mut tri_m[d * cols..(d + 1) * cols];
                            if n == 0 || (n == nlat - 1 && m % 2 == 0) {
                                dst_row.fill(T::ZERO);
                                continue;
                            }
                            for c in 0..cols {
                                tmp_row[c] = T::from_real(acc[d * cols + c]);
                            }
                            scale_vec_spec_row(dst_row, &tmp_row[..cols], n_factors[n], mode, tile);
                        }
                    };
                exec_tri_m(
                    par_m,
                    tri_blocks,
                    &|| (FixedMState::new(OTF_STRIP), vec![0.0_f64; max_d * cols]),
                    &run_vec_strip_m,
                );
            } else {
                let run_vec_panel_m =
                    |scratch: &mut VecPanelScratch<T>, (m, tri_m): &mut (usize, &mut [T])| {
                        let VecPanelScratch {
                            state,
                            v_row,
                            w_row,
                            v_e_blk,
                            w_e_blk,
                            v_o_blk,
                            w_o_blk,
                            gemm_tmp,
                        } = scratch;
                        let m = *m;
                        tri_m.fill(T::ZERO);
                        let zve_m = &rhs_zv_even[m * imm1_stride..m * imm1_stride + imm1 * cols];
                        let zwe_m = &rhs_zw_even[m * imid_stride..m * imid_stride + imid * cols];
                        let zvo_m = &rhs_zv_odd[m * imid_stride..m * imid_stride + imid * cols];
                        let zwo_m = &rhs_zw_odd[m * imm1_stride..m * imm1_stride + imm1 * cols];

                        let mut even_cnt = 0usize;
                        let mut odd_cnt = 0usize;
                        let mut even_ds = [0usize; OTF_PANEL_NB];
                        let mut odd_ds = [0usize; OTF_PANEL_NB];

                        let flush_parity =
                            |is_even: bool,
                             cnt: usize,
                             ds: &[usize; OTF_PANEL_NB],
                             v_blk: &[T],
                             w_blk: &[T],
                             tmp: &mut [T],
                             tri_dst: &mut [T]| {
                                if cnt == 0 {
                                    return;
                                }
                                let (v_cols, w_cols, zv_rhs, zw_rhs) = if is_even {
                                    (imm1, imid, zve_m, zwe_m)
                                } else {
                                    (imid, imm1, zvo_m, zwo_m)
                                };
                                T::faer_gemm(
                                    tmp,
                                    cnt,
                                    cols,
                                    Accum::Replace,
                                    v_blk,
                                    cnt,
                                    v_cols,
                                    true,
                                    zv_rhs,
                                    v_cols,
                                    cols,
                                );
                                if m > 0 && w_cols > 0 {
                                    T::faer_gemm(
                                        tmp,
                                        cnt,
                                        cols,
                                        Accum::Add,
                                        w_blk,
                                        cnt,
                                        w_cols,
                                        true,
                                        zw_rhs,
                                        w_cols,
                                        cols,
                                    );
                                }
                                for rr in 0..cnt {
                                    let d = ds[rr];
                                    let n = m + d;
                                    scale_vec_spec_row(
                                        &mut tri_dst[d * cols..(d + 1) * cols],
                                        &tmp[rr * cols..(rr + 1) * cols],
                                        n_factors[n],
                                        mode,
                                        tile,
                                    );
                                }
                            };

                        if m == 0 {
                            if ntrunc >= 1 {
                                state.init_strip(&tables.geom, 1, 0, imid);
                                for n in 1..=ntrunc {
                                    if n > 1 {
                                        state.step_to_next(&tables.geom, 1, n);
                                    }
                                    if n == nlat - 1 {
                                        continue;
                                    }
                                    state.emit_neg_p_into(v_row);
                                    if n % 2 == 0 {
                                        let v_dst =
                                            &mut v_e_blk[even_cnt * imm1..(even_cnt + 1) * imm1];
                                        copy_basis_f64(v_dst, &v_row[..imm1]);
                                        even_ds[even_cnt] = n;
                                        even_cnt += 1;
                                        if even_cnt == OTF_PANEL_NB {
                                            flush_parity(
                                                true, even_cnt, &even_ds, v_e_blk, w_e_blk,
                                                gemm_tmp, tri_m,
                                            );
                                            even_cnt = 0;
                                        }
                                    } else {
                                        let v_dst =
                                            &mut v_o_blk[odd_cnt * imid..(odd_cnt + 1) * imid];
                                        copy_basis_f64(v_dst, v_row);
                                        odd_ds[odd_cnt] = n;
                                        odd_cnt += 1;
                                        if odd_cnt == OTF_PANEL_NB {
                                            flush_parity(
                                                false, odd_cnt, &odd_ds, v_o_blk, w_o_blk,
                                                gemm_tmp, tri_m,
                                            );
                                            odd_cnt = 0;
                                        }
                                    }
                                }
                            }
                        } else {
                            state.init_strip(&tables.geom, m, 0, imid);
                            for n in m..=ntrunc {
                                if n > m {
                                    state.step_to_next(&tables.geom, m, n);
                                }
                                if n == nlat - 1 && m % 2 == 0 {
                                    continue;
                                }
                                state.emit_vw_into(&tables.geom, m, n, v_row, w_row);
                                let d = n - m;
                                if d % 2 == 0 {
                                    let v_dst =
                                        &mut v_e_blk[even_cnt * imm1..(even_cnt + 1) * imm1];
                                    copy_basis_f64(v_dst, &v_row[..imm1]);
                                    let w_dst =
                                        &mut w_e_blk[even_cnt * imid..(even_cnt + 1) * imid];
                                    copy_basis_f64(w_dst, w_row);
                                    even_ds[even_cnt] = d;
                                    even_cnt += 1;
                                    if even_cnt == OTF_PANEL_NB {
                                        flush_parity(
                                            true, even_cnt, &even_ds, v_e_blk, w_e_blk, gemm_tmp,
                                            tri_m,
                                        );
                                        even_cnt = 0;
                                    }
                                } else {
                                    let v_dst = &mut v_o_blk[odd_cnt * imid..(odd_cnt + 1) * imid];
                                    copy_basis_f64(v_dst, v_row);
                                    let w_dst = &mut w_o_blk[odd_cnt * imm1..(odd_cnt + 1) * imm1];
                                    copy_basis_f64(w_dst, &w_row[..imm1]);
                                    odd_ds[odd_cnt] = d;
                                    odd_cnt += 1;
                                    if odd_cnt == OTF_PANEL_NB {
                                        flush_parity(
                                            false, odd_cnt, &odd_ds, v_o_blk, w_o_blk, gemm_tmp,
                                            tri_m,
                                        );
                                        odd_cnt = 0;
                                    }
                                }
                            }
                        }
                        flush_parity(true, even_cnt, &even_ds, v_e_blk, w_e_blk, gemm_tmp, tri_m);
                        flush_parity(false, odd_cnt, &odd_ds, v_o_blk, w_o_blk, gemm_tmp, tri_m);
                    };
                let init_vec_panel = || VecPanelScratch {
                    state: FixedMState::new(imid),
                    v_row: vec![0.0_f64; imid],
                    w_row: vec![0.0_f64; imid],
                    v_e_blk: vec![T::ZERO; OTF_PANEL_NB * imm1],
                    w_e_blk: vec![T::ZERO; OTF_PANEL_NB * imid],
                    v_o_blk: vec![T::ZERO; OTF_PANEL_NB * imid],
                    w_o_blk: vec![T::ZERO; OTF_PANEL_NB * imm1],
                    gemm_tmp: vec![T::ZERO; OTF_PANEL_NB * cols],
                };
                exec_tri_m(par_m, tri_blocks, &init_vec_panel, &run_vec_panel_m);
            }
        }
    }

    /// Dedicated regular-grid on-the-fly vector analysis with inverted loop nesting:
    /// streams the Clenshaw-Curtis V and W bases once across all `nt` fields, reuses per-worker
    /// GEMM scratch, writes V-window results directly into output spectra, accumulates W-window
    /// results, and applies `n_factors` scaling and boundary zeroing once at the end.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn getvrtdivspec_regular_computed<T: TypedTables>(
        &self,
        tables: &ParityHarmonicTables<T>,
        ugrid: &ndarray::ArrayView3<'_, T>,
        vgrid: &ndarray::ArrayView3<'_, T>,
        out_vrt: Option<&mut [Complex<T>]>,
        out_div: Option<&mut [Complex<T>]>,
        ntrunc: usize,
        south_to_north: bool,
        mode: VectorMode,
    ) -> Result<(), String> {
        let nt = ugrid.shape()[0];
        let nmdim = crate::spectral::nmdim_from_ntrunc(ntrunc);
        let imid = tables.imid;
        let imm1 = tables.imm1;
        let mmax = tables.mmax_vector.min(ntrunc + 1);
        if nt == 0 || mmax == 0 {
            return Ok(());
        }

        let nlat = self.nlat;
        let nlon = self.nlon;
        let inv_nlon = T::from_real(1.0 / (nlon as f64));
        let weights_scale = &tables.weights_div_nlon;
        let inv_r = 1.0 / self.rsphere;

        let mut n_factors = vec![T::ZERO; ntrunc + 1];
        for n in 1..=ntrunc {
            let nf = n as f64;
            n_factors[n] = T::from_real((nf * (nf + 1.0)).sqrt() * inv_r);
        }

        let col_mult = match mode {
            VectorMode::VrtDiv => 4,
            VectorMode::DivOnly | VectorMode::VrtOnly => 2,
        };

        let fft_pair = self.fft::<T>().get_or_plan(nlon);
        let r2c = fft_pair.r2c.as_ref();
        let scratch_len = r2c.get_scratch_len();

        let window_m = regular_window_m(ntrunc, imid);
        let win_m = window_m.max(2) + (window_m.max(2) % 2);
        // ZW seed window covers m = 0..m_cap.min(3), so width can be up to 3 even if win_m == 2.
        let max_win_m = win_m.max(3);
        let max_rows = rows_even_for_m(0, ntrunc)
            .max(rows_odd_for_m(0, ntrunc))
            .max(1);

        let budget = regular_fourier_budget_bytes();
        let compact_fourier_bytes = nt
            .saturating_mul(2 * (imid + imm1).saturating_mul(mmax))
            .saturating_mul(2 * T::BYTES);
        let win_per_field_bytes = max_win_m
            .saturating_mul(imid + imm1 + ntrunc + 1)
            .saturating_mul(col_mult * T::BYTES);
        let precompute_fourier =
            compact_fourier_bytes.saturating_add(win_per_field_bytes) <= budget;

        let max_win_tile = if precompute_fourier {
            let rem = budget.saturating_sub(compact_fourier_bytes);
            (rem / win_per_field_bytes.max(1))
                .clamp(1, MAX_TILE_SIZE)
                .min(nt)
        } else {
            let tiled_win_per_field =
                win_per_field_bytes + 4 * max_win_m * (imid + imm1) * T::BYTES;
            compute_tile_size(tiled_win_per_field, nt)
        };

        let mut ve_all = if precompute_fourier {
            vec![T::complex_zero(); nt * imid * mmax]
        } else {
            Vec::new()
        };
        let mut vo_all = if precompute_fourier {
            vec![T::complex_zero(); nt * imm1 * mmax]
        } else {
            Vec::new()
        };
        let mut we_all = if precompute_fourier {
            vec![T::complex_zero(); nt * imid * mmax]
        } else {
            Vec::new()
        };
        let mut wo_all = if precompute_fourier {
            vec![T::complex_zero(); nt * imm1 * mmax]
        } else {
            Vec::new()
        };

        if precompute_fourier {
            fold_fft_vector_tile(
                r2c,
                scratch_len,
                ugrid,
                vgrid,
                0,
                nt,
                nlat,
                nlon,
                imid,
                imm1,
                0,
                mmax,
                south_to_north,
                false,
                inv_nlon,
                weights_scale,
                &mut ve_all,
                &mut vo_all,
                &mut we_all,
                &mut wo_all,
            )?;
        }

        let max_cols = col_mult * max_win_tile;
        // padded_stride(s) adds at most 8, so imid * max_cols + 8 upper-bounds both imid and imm1
        // strides across full and partial tiles (even when imm1 * cols is a multiple of 64).
        let max_rhs_stride = imid * max_cols + 8;
        let max_win_tri_len = max_win_m * (ntrunc + 1);

        struct RegularVecWinState<'a, T> {
            out_vrt: Option<&'a mut [Complex<T>]>,
            out_div: Option<&'a mut [Complex<T>]>,
            rhs_even_win: Vec<T>,
            rhs_odd_win: Vec<T>,
            spec_win: Vec<T>,
            ve_win: Vec<Complex<T>>,
            vo_win: Vec<Complex<T>>,
            we_win: Vec<Complex<T>>,
            wo_win: Vec<Complex<T>>,
            first_err: Option<String>,
        }

        let state_cell = Mutex::new(RegularVecWinState {
            out_vrt,
            out_div,
            rhs_even_win: vec![T::ZERO; max_win_m * max_rhs_stride],
            rhs_odd_win: vec![T::ZERO; max_win_m * max_rhs_stride],
            spec_win: vec![T::ZERO; max_win_tri_len * max_cols],
            ve_win: if precompute_fourier {
                Vec::new()
            } else {
                vec![T::complex_zero(); max_win_tile * imid * max_win_m]
            },
            vo_win: if precompute_fourier {
                Vec::new()
            } else {
                vec![T::complex_zero(); max_win_tile * imm1 * max_win_m]
            },
            we_win: if precompute_fourier {
                Vec::new()
            } else {
                vec![T::complex_zero(); max_win_tile * imid * max_win_m]
            },
            wo_win: if precompute_fourier {
                Vec::new()
            } else {
                vec![T::complex_zero(); max_win_tile * imm1 * max_win_m]
            },
            first_err: None,
        });

        let scratch_pool: WorkerScratch<(Vec<T>, Vec<T>)> = WorkerScratch::new(active_threads());

        let process_window =
            |is_w: bool, m_start: usize, m_end: usize, n_stride: usize, zw_buf: &[f64]| {
                let m_eff_start = if is_w { m_start.max(1) } else { m_start };
                if m_eff_start >= m_end {
                    return;
                }
                let mut st = state_cell
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if st.first_err.is_some() {
                    return;
                }
                let w_m = m_end - m_eff_start;
                let m_win_base = spectral_offset(m_eff_start, ntrunc);
                let win_tri_len = spectral_offset(m_end, ntrunc) - m_win_base;

                let mut start = 0usize;
                while start < nt {
                    let tile = (nt - start).min(max_win_tile);
                    let cols = col_mult * tile;
                    let imm1_stride = padded_stride(imm1 * cols);
                    let imid_stride = padded_stride(imid * cols);
                    let (e_rows, e_stride, o_rows, o_stride) = if is_w {
                        (imid, imid_stride, imm1, imm1_stride)
                    } else {
                        (imm1, imm1_stride, imid, imid_stride)
                    };
                    let par_m = w_m >= 2 && mmax * imid * cols >= PAR_WORK_THRESHOLD;

                    if !precompute_fourier {
                        let RegularVecWinState {
                            ve_win,
                            vo_win,
                            we_win,
                            wo_win,
                            first_err,
                            ..
                        } = &mut *st;
                        if let Err(err) = fold_fft_vector_tile(
                            r2c,
                            scratch_len,
                            ugrid,
                            vgrid,
                            start,
                            tile,
                            nlat,
                            nlon,
                            imid,
                            imm1,
                            m_eff_start,
                            m_end,
                            south_to_north,
                            false,
                            inv_nlon,
                            weights_scale,
                            ve_win,
                            vo_win,
                            we_win,
                            wo_win,
                        ) {
                            *first_err = Some(err);
                            return;
                        }
                    }

                    let RegularVecWinState {
                        out_vrt,
                        out_div,
                        rhs_even_win,
                        rhs_odd_win,
                        spec_win,
                        ve_win,
                        vo_win,
                        we_win,
                        wo_win,
                        ..
                    } = &mut *st;

                    let (src_ve, src_vo, src_we, src_wo, field_off, src_m_stride, src_m_off) =
                        if precompute_fourier {
                            (
                                ve_all.as_slice(),
                                vo_all.as_slice(),
                                we_all.as_slice(),
                                wo_all.as_slice(),
                                start,
                                mmax,
                                m_eff_start,
                            )
                        } else {
                            (
                                ve_win.as_slice(),
                                vo_win.as_slice(),
                                we_win.as_slice(),
                                wo_win.as_slice(),
                                0,
                                w_m,
                                0,
                            )
                        };

                    let pack_vec_m = |(dm, (rhs_e_m, rhs_o_m)): (usize, (&mut [T], &mut [T]))| {
                        let m_idx = src_m_off + dm;
                        if !is_w {
                            for i in 0..imm1 {
                                for tk in 0..tile {
                                    let base = ((field_off + tk) * imm1 + i) * src_m_stride + m_idx;
                                    let vo = src_vo[base];
                                    let wo = src_wo[base];
                                    let off = i * cols;
                                    match mode {
                                        VectorMode::VrtDiv => {
                                            rhs_e_m[off + 4 * tk] = vo.re;
                                            rhs_e_m[off + 4 * tk + 1] = vo.im;
                                            rhs_e_m[off + 4 * tk + 2] = -wo.re;
                                            rhs_e_m[off + 4 * tk + 3] = -wo.im;
                                        }
                                        VectorMode::DivOnly => {
                                            rhs_e_m[off + 2 * tk] = vo.re;
                                            rhs_e_m[off + 2 * tk + 1] = vo.im;
                                        }
                                        VectorMode::VrtOnly => {
                                            rhs_e_m[off + 2 * tk] = -wo.re;
                                            rhs_e_m[off + 2 * tk + 1] = -wo.im;
                                        }
                                    }
                                }
                            }
                            for i in 0..imid {
                                for tk in 0..tile {
                                    let base = ((field_off + tk) * imid + i) * src_m_stride + m_idx;
                                    let ve = src_ve[base];
                                    let we = src_we[base];
                                    let off = i * cols;
                                    match mode {
                                        VectorMode::VrtDiv => {
                                            rhs_o_m[off + 4 * tk] = ve.re;
                                            rhs_o_m[off + 4 * tk + 1] = ve.im;
                                            rhs_o_m[off + 4 * tk + 2] = -we.re;
                                            rhs_o_m[off + 4 * tk + 3] = -we.im;
                                        }
                                        VectorMode::DivOnly => {
                                            rhs_o_m[off + 2 * tk] = ve.re;
                                            rhs_o_m[off + 2 * tk + 1] = ve.im;
                                        }
                                        VectorMode::VrtOnly => {
                                            rhs_o_m[off + 2 * tk] = -we.re;
                                            rhs_o_m[off + 2 * tk + 1] = -we.im;
                                        }
                                    }
                                }
                            }
                        } else {
                            for i in 0..imid {
                                for tk in 0..tile {
                                    let base = ((field_off + tk) * imid + i) * src_m_stride + m_idx;
                                    let ve = src_ve[base];
                                    let we = src_we[base];
                                    let off = i * cols;
                                    match mode {
                                        VectorMode::VrtDiv => {
                                            rhs_e_m[off + 4 * tk] = we.im;
                                            rhs_e_m[off + 4 * tk + 1] = -we.re;
                                            rhs_e_m[off + 4 * tk + 2] = ve.im;
                                            rhs_e_m[off + 4 * tk + 3] = -ve.re;
                                        }
                                        VectorMode::DivOnly => {
                                            rhs_e_m[off + 2 * tk] = we.im;
                                            rhs_e_m[off + 2 * tk + 1] = -we.re;
                                        }
                                        VectorMode::VrtOnly => {
                                            rhs_e_m[off + 2 * tk] = ve.im;
                                            rhs_e_m[off + 2 * tk + 1] = -ve.re;
                                        }
                                    }
                                }
                            }
                            for i in 0..imm1 {
                                for tk in 0..tile {
                                    let base = ((field_off + tk) * imm1 + i) * src_m_stride + m_idx;
                                    let vo = src_vo[base];
                                    let wo = src_wo[base];
                                    let off = i * cols;
                                    match mode {
                                        VectorMode::VrtDiv => {
                                            rhs_o_m[off + 4 * tk] = wo.im;
                                            rhs_o_m[off + 4 * tk + 1] = -wo.re;
                                            rhs_o_m[off + 4 * tk + 2] = vo.im;
                                            rhs_o_m[off + 4 * tk + 3] = -vo.re;
                                        }
                                        VectorMode::DivOnly => {
                                            rhs_o_m[off + 2 * tk] = wo.im;
                                            rhs_o_m[off + 2 * tk + 1] = -wo.re;
                                        }
                                        VectorMode::VrtOnly => {
                                            rhs_o_m[off + 2 * tk] = vo.im;
                                            rhs_o_m[off + 2 * tk + 1] = -vo.re;
                                        }
                                    }
                                }
                            }
                        }
                    };
                    if par_m {
                        par_zip2_chunks_mut(
                            &mut rhs_even_win[..w_m * e_stride],
                            e_stride,
                            &mut rhs_odd_win[..w_m * o_stride],
                            o_stride,
                            |idx, re_m, ro_m| pack_vec_m((idx, (re_m, ro_m))),
                        );
                    } else {
                        rhs_even_win[..w_m * e_stride]
                            .chunks_mut(e_stride)
                            .zip(rhs_odd_win[..w_m * o_stride].chunks_mut(o_stride))
                            .enumerate()
                            .for_each(pack_vec_m);
                    }

                    let mut tri_win = split_window_triangular_mut(
                        &mut spec_win[..win_tri_len * cols],
                        m_eff_start,
                        m_end,
                        ntrunc,
                        cols,
                    );
                    let run_win_m =
                        |(z_blk, gemm_tmp): &mut (Vec<T>, Vec<T>),
                         (m, tri_m): &mut (usize, &mut [T])| {
                            let m = *m;
                            let dm = m - m_eff_start;
                            let buf_m = &zw_buf[(m - m_start) * n_stride * imid..];
                            let ne = rows_even_for_m(m, ntrunc);
                            let rhs_e_m =
                                &rhs_even_win[dm * e_stride..dm * e_stride + e_rows * cols];
                            gemm_regular_parity(
                                ne, e_rows, imid, cols, m, 0, nlat, true, false, buf_m, rhs_e_m,
                                z_blk, gemm_tmp, tri_m,
                            );
                            let no = rows_odd_for_m(m, ntrunc);
                            let rhs_o_m =
                                &rhs_odd_win[dm * o_stride..dm * o_stride + o_rows * cols];
                            gemm_regular_parity(
                                no, o_rows, imid, cols, m, 1, nlat, true, false, buf_m, rhs_o_m,
                                z_blk, gemm_tmp, tri_m,
                            );
                        };
                    exec_tri_m_pool(
                        par_m,
                        &scratch_pool,
                        &mut tri_win,
                        &|| {
                            (
                                vec![T::ZERO; max_rows * imid],
                                vec![T::ZERO; max_rows * max_cols],
                            )
                        },
                        &run_win_m,
                    );

                    let par_scatter = tile >= 2 && tile * win_tri_len >= PAR_WORK_THRESHOLD;
                    match mode {
                        VectorMode::VrtDiv => {
                            if let (Some(vrt_all), Some(div_all)) =
                                (out_vrt.as_deref_mut(), out_div.as_deref_mut())
                            {
                                let v_tile = &mut vrt_all[start * nmdim..(start + tile) * nmdim];
                                let d_tile = &mut div_all[start * nmdim..(start + tile) * nmdim];
                                let scatter_both = |(tk, (v_row, d_row)): (
                                    usize,
                                    (&mut [Complex<T>], &mut [Complex<T>]),
                                )| {
                                    let v_dst = &mut v_row[m_win_base..m_win_base + win_tri_len];
                                    let d_dst = &mut d_row[m_win_base..m_win_base + win_tri_len];
                                    if is_w {
                                        for local_nm in 0..win_tri_len {
                                            let idx = local_nm * cols + 4 * tk;
                                            d_dst[local_nm].re += spec_win[idx];
                                            d_dst[local_nm].im += spec_win[idx + 1];
                                            v_dst[local_nm].re += spec_win[idx + 2];
                                            v_dst[local_nm].im += spec_win[idx + 3];
                                        }
                                    } else {
                                        for local_nm in 0..win_tri_len {
                                            let idx = local_nm * cols + 4 * tk;
                                            d_dst[local_nm] =
                                                Complex::new(spec_win[idx], spec_win[idx + 1]);
                                            v_dst[local_nm] =
                                                Complex::new(spec_win[idx + 2], spec_win[idx + 3]);
                                        }
                                    }
                                };
                                if par_scatter {
                                    par_zip2_chunks_mut(
                                        v_tile,
                                        nmdim,
                                        d_tile,
                                        nmdim,
                                        |tk, v_row, d_row| scatter_both((tk, (v_row, d_row))),
                                    );
                                } else {
                                    v_tile
                                        .chunks_mut(nmdim)
                                        .zip(d_tile.chunks_mut(nmdim))
                                        .enumerate()
                                        .for_each(scatter_both);
                                }
                            }
                        }
                        VectorMode::DivOnly | VectorMode::VrtOnly => {
                            let target = if mode == VectorMode::DivOnly {
                                out_div.as_deref_mut()
                            } else {
                                out_vrt.as_deref_mut()
                            };
                            if let Some(out_all) = target {
                                let o_tile = &mut out_all[start * nmdim..(start + tile) * nmdim];
                                let scatter_one = |(tk, o_row): (usize, &mut [Complex<T>])| {
                                    let dst = &mut o_row[m_win_base..m_win_base + win_tri_len];
                                    if is_w {
                                        for (local_nm, c_dst) in dst.iter_mut().enumerate() {
                                            let idx = local_nm * cols + 2 * tk;
                                            c_dst.re += spec_win[idx];
                                            c_dst.im += spec_win[idx + 1];
                                        }
                                    } else {
                                        for (local_nm, c_dst) in dst.iter_mut().enumerate() {
                                            let idx = local_nm * cols + 2 * tk;
                                            *c_dst = Complex::new(spec_win[idx], spec_win[idx + 1]);
                                        }
                                    }
                                };
                                if par_scatter {
                                    par_chunks_mut(o_tile, nmdim, |tk, row| scatter_one((tk, row)));
                                } else {
                                    o_tile.chunks_mut(nmdim).enumerate().for_each(scatter_one);
                                }
                            }
                        }
                    }

                    start += tile;
                }
            };

        #[cfg(test)]
        REGULAR_VECTOR_STREAM_CALLS.with(|c| c.set(c.get() + 1));

        stream_regular_vector_zw_windowed(
            nlat,
            ntrunc,
            mmax,
            &tables.colats_nh,
            window_m,
            |m_start, m_end, n_stride, v_buf| {
                process_window(false, m_start, m_end, n_stride, v_buf);
            },
            |m_start, m_end, n_stride, w_buf| {
                process_window(true, m_start, m_end, n_stride, w_buf);
            },
        );

        let mut st = state_cell
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(err) = st.first_err.take() {
            return Err(err);
        }

        // Apply n_factors[n] scaling and (n == 0 || (n == nlat - 1 && m % 2 == 0)) zeroing once.
        let m_active_len = if mmax == 0 {
            0
        } else {
            spectral_offset(mmax, ntrunc)
        };
        let scale_field = |row: &mut [Complex<T>], negate: bool| {
            for m in 0..mmax {
                let m_base = spectral_offset(m, ntrunc);
                let d_count = ntrunc + 1 - m;
                let slice = &mut row[m_base..m_base + d_count];
                for (d, val) in slice.iter_mut().enumerate() {
                    let n = m + d;
                    if n == 0 || (n == nlat - 1 && m % 2 == 0) {
                        *val = T::complex_zero();
                    } else {
                        let nf = if negate { -n_factors[n] } else { n_factors[n] };
                        *val = Complex::new(nf * val.re, nf * val.im);
                    }
                }
            }
            if m_active_len < nmdim {
                row[m_active_len..nmdim].fill(T::complex_zero());
            }
        };

        let par_finalize = nt >= 2 && nt * nmdim >= PAR_WORK_THRESHOLD;
        if let Some(div_all) = st.out_div.as_deref_mut() {
            if matches!(mode, VectorMode::VrtDiv | VectorMode::DivOnly) {
                if par_finalize {
                    par_chunks_mut(&mut div_all[..nt * nmdim], nmdim, |_tk, row| {
                        scale_field(row, true);
                    });
                } else {
                    div_all[..nt * nmdim]
                        .chunks_mut(nmdim)
                        .for_each(|row| scale_field(row, true));
                }
            }
        }
        if let Some(vrt_all) = st.out_vrt.as_deref_mut() {
            if matches!(mode, VectorMode::VrtDiv | VectorMode::VrtOnly) {
                if par_finalize {
                    par_chunks_mut(&mut vrt_all[..nt * nmdim], nmdim, |_tk, row| {
                        scale_field(row, false);
                    });
                } else {
                    vrt_all[..nt * nmdim]
                        .chunks_mut(nmdim)
                        .for_each(|row| scale_field(row, false));
                }
            }
        }

        Ok(())
    }

    /// On-the-fly vector spherical harmonic synthesis (Steps 1 & 2).
    #[inline(never)]
    pub(crate) fn getuv_computed<T: TypedTables>(
        &self,
        tables: &ParityHarmonicTables<T>,
        ctx: &UvSpecCtx<'_, T>,
        n_factors: &[T],
        vw_e_buf: &mut [T],
        vw_o_buf: &mut [T],
    ) {
        let imid = tables.imid;
        let imm1 = tables.imm1;
        let nlat = self.nlat;
        let ntrunc = ctx.ntrunc;
        let cols = ctx.cols;
        let mmax = ctx.mmax;

        if ctx.eff_tile == 1 {
            let max_d = ntrunc + 1;
            let do_uv_strip_m =
                |(state, vw_coeffs): &mut (FixedMState, Vec<[f64; 8]>),
                 (m, (vwe_m, vwo_m)): (usize, (&mut [T], &mut [T]))| {
                    let m_base = spectral_offset(m, ntrunc);
                    let d_count = ntrunc + 1 - m;
                    for (d, coeff) in vw_coeffs[..d_count].iter_mut().enumerate() {
                        let n = m + d;
                        let nm = m_base + d;
                        if n == 0 || (n == nlat - 1 && m % 2 == 0) {
                            *coeff = [0.0; 8];
                            continue;
                        }
                        let (bre, bim, ncre, ncim) = uv_coeff_pair(ctx, 0, m, nm, n_factors[n]);
                        let (bre, bim, ncre, ncim) =
                            (bre.to_f64(), bim.to_f64(), ncre.to_f64(), ncim.to_f64());
                        *coeff = [bre, bim, ncre, ncim, ncim, -ncre, -bim, bre];
                    }

                    let vwe_active = &mut vwe_m[..imid * 4];
                    let vwo_active = &mut vwo_m[..imm1 * 4];
                    let mut v_strip = [0.0_f64; OTF_STRIP];
                    let mut w_strip = [0.0_f64; OTF_STRIP];
                    let mut vwe_acc = [0.0_f64; OTF_STRIP * 4];
                    let mut vwo_acc = [0.0_f64; OTF_STRIP * 4];

                    for i_start in (0..imid).step_by(OTF_STRIP) {
                        let i_end = (i_start + OTF_STRIP).min(imid);
                        let imid_len = i_end - i_start;
                        let imm1_len = i_end.min(imm1).saturating_sub(i_start);
                        uv_strip_step_f64(
                            state,
                            &tables.geom,
                            m,
                            ntrunc,
                            nlat,
                            i_start,
                            i_end,
                            imid_len,
                            imm1_len,
                            &vw_coeffs[..d_count],
                            &mut v_strip,
                            &mut w_strip,
                            &mut vwe_acc,
                            &mut vwo_acc,
                        );

                        copy_real_f64(
                            &mut vwe_active[i_start * 4..i_end * 4],
                            &vwe_acc[..imid_len * 4],
                        );
                        if imm1_len > 0 {
                            copy_real_f64(
                                &mut vwo_active[i_start * 4..(i_start + imm1_len) * 4],
                                &vwo_acc[..imm1_len * 4],
                            );
                        }
                    }
                };
            exec_eo_m(
                ctx.par_m,
                vw_e_buf,
                vw_o_buf,
                ctx.imid_stride,
                ctx.imm1_stride,
                mmax,
                &|| (FixedMState::new(OTF_STRIP), vec![[0.0_f64; 8]; max_d]),
                &do_uv_strip_m,
            );
        } else {
            let rhs_stride = if ctx.has_div && ctx.has_vrt {
                cols
            } else {
                ctx.rhs_half_cols
            };
            let do_uv_panel_m =
                |scratch: &mut UvPanelScratch<T>,
                 (m, (vwe_m, vwo_m)): (usize, (&mut [T], &mut [T]))| {
                    let UvPanelScratch {
                        state,
                        v_row,
                        w_row,
                        v_e_blk,
                        w_e_blk,
                        v_o_blk,
                        w_o_blk,
                        v_e_rhs,
                        w_e_rhs,
                        v_o_rhs,
                        w_o_rhs,
                    } = scratch;
                    let m_base = spectral_offset(m, ntrunc);
                    let vwe_active = &mut vwe_m[..imid * cols];
                    let vwo_active = &mut vwo_m[..imm1 * cols];
                    vwe_active.fill(T::ZERO);
                    vwo_active.fill(T::ZERO);

                    let mut even_cnt = 0usize;
                    let mut odd_cnt = 0usize;
                    if m == 0 {
                        if ntrunc >= 1 {
                            state.init_strip(&tables.geom, 1, 0, imid);
                            for (n, &nf) in n_factors.iter().enumerate().take(ntrunc + 1).skip(1) {
                                if n > 1 {
                                    state.step_to_next(&tables.geom, 1, n);
                                }
                                if n == nlat - 1 {
                                    continue;
                                }
                                state.emit_neg_p_into(v_row);
                                if n % 2 == 0 {
                                    let v_dst =
                                        &mut v_e_blk[even_cnt * imm1..(even_cnt + 1) * imm1];
                                    copy_basis_f64(v_dst, &v_row[..imm1]);
                                    let vr_dst = &mut v_e_rhs
                                        [even_cnt * rhs_stride..(even_cnt + 1) * rhs_stride];
                                    let wr_dst = &mut w_e_rhs
                                        [even_cnt * rhs_stride..(even_cnt + 1) * rhs_stride];
                                    pack_uv_rhs_row(ctx, vr_dst, wr_dst, m, n, nf);
                                    even_cnt += 1;
                                    if even_cnt == OTF_PANEL_NB {
                                        flush_uv_panel(
                                            ctx, imid, imm1, true, m, even_cnt, v_e_blk, w_e_blk,
                                            v_e_rhs, w_e_rhs, vwe_active, vwo_active,
                                        );
                                        even_cnt = 0;
                                    }
                                } else {
                                    let v_dst = &mut v_o_blk[odd_cnt * imid..(odd_cnt + 1) * imid];
                                    copy_basis_f64(v_dst, v_row);
                                    let vr_dst = &mut v_o_rhs
                                        [odd_cnt * rhs_stride..(odd_cnt + 1) * rhs_stride];
                                    let wr_dst = &mut w_o_rhs
                                        [odd_cnt * rhs_stride..(odd_cnt + 1) * rhs_stride];
                                    pack_uv_rhs_row(ctx, vr_dst, wr_dst, m, n, nf);
                                    odd_cnt += 1;
                                    if odd_cnt == OTF_PANEL_NB {
                                        flush_uv_panel(
                                            ctx, imid, imm1, false, m, odd_cnt, v_o_blk, w_o_blk,
                                            v_o_rhs, w_o_rhs, vwe_active, vwo_active,
                                        );
                                        odd_cnt = 0;
                                    }
                                }
                            }
                        }
                    } else {
                        state.init_strip(&tables.geom, m, 0, imid);
                        for (n, &nf) in n_factors.iter().enumerate().take(ntrunc + 1).skip(m) {
                            if n > m {
                                state.step_to_next(&tables.geom, m, n);
                            }
                            if n == nlat - 1 && m % 2 == 0 {
                                continue;
                            }
                            state.emit_vw_into(&tables.geom, m, n, v_row, w_row);
                            let nm = m_base + (n - m);
                            if (n - m) % 2 == 0 {
                                let v_dst = &mut v_e_blk[even_cnt * imm1..(even_cnt + 1) * imm1];
                                copy_basis_f64(v_dst, &v_row[..imm1]);
                                let w_dst = &mut w_e_blk[even_cnt * imid..(even_cnt + 1) * imid];
                                copy_basis_f64(w_dst, w_row);
                                let vr_dst = &mut v_e_rhs
                                    [even_cnt * rhs_stride..(even_cnt + 1) * rhs_stride];
                                let wr_dst = &mut w_e_rhs
                                    [even_cnt * rhs_stride..(even_cnt + 1) * rhs_stride];
                                pack_uv_rhs_row(ctx, vr_dst, wr_dst, m, nm, nf);
                                even_cnt += 1;
                                if even_cnt == OTF_PANEL_NB {
                                    flush_uv_panel(
                                        ctx, imid, imm1, true, m, even_cnt, v_e_blk, w_e_blk,
                                        v_e_rhs, w_e_rhs, vwe_active, vwo_active,
                                    );
                                    even_cnt = 0;
                                }
                            } else {
                                let v_dst = &mut v_o_blk[odd_cnt * imid..(odd_cnt + 1) * imid];
                                copy_basis_f64(v_dst, v_row);
                                let w_dst = &mut w_o_blk[odd_cnt * imm1..(odd_cnt + 1) * imm1];
                                copy_basis_f64(w_dst, &w_row[..imm1]);
                                let vr_dst =
                                    &mut v_o_rhs[odd_cnt * rhs_stride..(odd_cnt + 1) * rhs_stride];
                                let wr_dst =
                                    &mut w_o_rhs[odd_cnt * rhs_stride..(odd_cnt + 1) * rhs_stride];
                                pack_uv_rhs_row(ctx, vr_dst, wr_dst, m, nm, nf);
                                odd_cnt += 1;
                                if odd_cnt == OTF_PANEL_NB {
                                    flush_uv_panel(
                                        ctx, imid, imm1, false, m, odd_cnt, v_o_blk, w_o_blk,
                                        v_o_rhs, w_o_rhs, vwe_active, vwo_active,
                                    );
                                    odd_cnt = 0;
                                }
                            }
                        }
                    }
                    flush_uv_panel(
                        ctx, imid, imm1, true, m, even_cnt, v_e_blk, w_e_blk, v_e_rhs, w_e_rhs,
                        vwe_active, vwo_active,
                    );
                    flush_uv_panel(
                        ctx, imid, imm1, false, m, odd_cnt, v_o_blk, w_o_blk, v_o_rhs, w_o_rhs,
                        vwe_active, vwo_active,
                    );
                };
            let init_uv_panel = || UvPanelScratch {
                state: FixedMState::new(imid),
                v_row: vec![0.0_f64; imid],
                w_row: vec![0.0_f64; imid],
                v_e_blk: vec![T::ZERO; OTF_PANEL_NB * imm1],
                w_e_blk: vec![T::ZERO; OTF_PANEL_NB * imid],
                v_o_blk: vec![T::ZERO; OTF_PANEL_NB * imid],
                w_o_blk: vec![T::ZERO; OTF_PANEL_NB * imm1],
                v_e_rhs: vec![T::ZERO; OTF_PANEL_NB * rhs_stride],
                w_e_rhs: vec![T::ZERO; OTF_PANEL_NB * rhs_stride],
                v_o_rhs: vec![T::ZERO; OTF_PANEL_NB * rhs_stride],
                w_o_rhs: vec![T::ZERO; OTF_PANEL_NB * rhs_stride],
            };
            exec_eo_m(
                ctx.par_m,
                vw_e_buf,
                vw_o_buf,
                ctx.imid_stride,
                ctx.imm1_stride,
                mmax,
                &init_uv_panel,
                &do_uv_panel_m,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectral::nmdim_from_ntrunc;

    fn make_deterministic_grid<T: TypedTables>(
        nt: usize,
        nlat: usize,
        nlon: usize,
        seed: usize,
    ) -> ndarray::Array3<T> {
        let mut data = Vec::with_capacity(nt * nlat * nlon);
        for k in 0..nt {
            for i in 0..nlat {
                for j in 0..nlon {
                    let x = ((k * 31 + i * 17 + j * 13 + seed) as f64) * 0.137;
                    let val = x.sin() + 0.5 * (2.3 * x).cos();
                    data.push(T::from_real(val));
                }
            }
        }
        ndarray::Array3::from_shape_vec((nt, nlat, nlon), data).expect("valid shape")
    }

    fn assert_complex_close<T: TypedTables>(
        actual: &[Complex<T>],
        expected: &[Complex<T>],
        tol: f64,
    ) {
        assert_eq!(actual.len(), expected.len());
        let max_mag = expected
            .iter()
            .map(|c| c.re.to_f64().hypot(c.im.to_f64()))
            .fold(1.0_f64, f64::max);
        let limit = tol * max_mag;
        for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            let dr = (a.re.to_f64() - e.re.to_f64()).abs();
            let di = (a.im.to_f64() - e.im.to_f64()).abs();
            assert!(
                dr <= limit && di <= limit,
                "mismatch at {idx}: actual=({}, {}), expected=({}, {}), dr={dr}, di={di}, limit={limit}",
                a.re.to_f64(),
                a.im.to_f64(),
                e.re.to_f64(),
                e.im.to_f64(),
            );
        }
    }

    fn check_regular_otf_case<T: TypedTables>(
        nlat: usize,
        nlon: usize,
        nt: usize,
        south_to_north: bool,
        budget_override: Option<usize>,
        tol: f64,
    ) {
        let ntrunc = nlat - 1;
        let nmdim = nmdim_from_ntrunc(ntrunc);
        let stored = FullGridEngine::new(
            nlon,
            nlat,
            6.3712e6,
            GridType::Regular,
            "stored".to_string(),
            None,
        )
        .expect("stored engine");
        let computed = FullGridEngine::new(
            nlon,
            nlat,
            6.3712e6,
            GridType::Regular,
            "computed".to_string(),
            None,
        )
        .expect("computed engine");

        let s_grid = make_deterministic_grid::<T>(nt, nlat, nlon, 7);
        let u_grid = make_deterministic_grid::<T>(nt, nlat, nlon, 19);
        let v_grid = make_deterministic_grid::<T>(nt, nlat, nlon, 43);

        let mut s_ref = vec![T::complex_zero(); nt * nmdim];
        stored
            .grdtospec(&s_grid.view(), &mut s_ref, ntrunc, south_to_north)
            .expect("stored grdtospec");

        let mut vrt_ref = vec![T::complex_zero(); nt * nmdim];
        let mut div_ref = vec![T::complex_zero(); nt * nmdim];
        stored
            .getvrtdivspec(
                &u_grid.view(),
                &v_grid.view(),
                Some(&mut vrt_ref),
                Some(&mut div_ref),
                ntrunc,
                south_to_north,
                VectorMode::VrtDiv,
            )
            .expect("stored getvrtdivspec");

        TEST_FOURIER_BUDGET_OVERRIDE.with(|b| b.set(budget_override));

        // Scalar single-pass check
        let before_s = REGULAR_SCALAR_STREAM_CALLS.with(Cell::get);
        let mut s_cmp = vec![T::complex_zero(); nt * nmdim];
        computed
            .grdtospec(&s_grid.view(), &mut s_cmp, ntrunc, south_to_north)
            .expect("computed grdtospec");
        let after_s = REGULAR_SCALAR_STREAM_CALLS.with(Cell::get);
        assert_eq!(
            after_s - before_s,
            1,
            "expected exactly 1 scalar stream pass"
        );
        assert_complex_close(&s_cmp, &s_ref, tol);

        // Vector VrtDiv single-pass check
        let before_v = REGULAR_VECTOR_STREAM_CALLS.with(Cell::get);
        let mut vrt_cmp = vec![T::complex_zero(); nt * nmdim];
        let mut div_cmp = vec![T::complex_zero(); nt * nmdim];
        computed
            .getvrtdivspec(
                &u_grid.view(),
                &v_grid.view(),
                Some(&mut vrt_cmp),
                Some(&mut div_cmp),
                ntrunc,
                south_to_north,
                VectorMode::VrtDiv,
            )
            .expect("computed getvrtdivspec VrtDiv");
        let after_v = REGULAR_VECTOR_STREAM_CALLS.with(Cell::get);
        assert_eq!(
            after_v - before_v,
            1,
            "expected exactly 1 vector stream pass for VrtDiv"
        );
        assert_complex_close(&vrt_cmp, &vrt_ref, tol * 10.0);
        assert_complex_close(&div_cmp, &div_ref, tol * 10.0);

        // Vector VrtOnly single-pass check
        let before_vo = REGULAR_VECTOR_STREAM_CALLS.with(Cell::get);
        let mut vrt_only = vec![T::complex_zero(); nt * nmdim];
        computed
            .getvrtdivspec(
                &u_grid.view(),
                &v_grid.view(),
                Some(&mut vrt_only),
                None,
                ntrunc,
                south_to_north,
                VectorMode::VrtOnly,
            )
            .expect("computed getvrtdivspec VrtOnly");
        assert_eq!(
            REGULAR_VECTOR_STREAM_CALLS.with(Cell::get) - before_vo,
            1,
            "expected exactly 1 vector stream pass for VrtOnly"
        );
        assert_complex_close(&vrt_only, &vrt_ref, tol * 10.0);

        // Vector DivOnly single-pass check
        let before_do = REGULAR_VECTOR_STREAM_CALLS.with(Cell::get);
        let mut div_only = vec![T::complex_zero(); nt * nmdim];
        computed
            .getvrtdivspec(
                &u_grid.view(),
                &v_grid.view(),
                None,
                Some(&mut div_only),
                ntrunc,
                south_to_north,
                VectorMode::DivOnly,
            )
            .expect("computed getvrtdivspec DivOnly");
        assert_eq!(
            REGULAR_VECTOR_STREAM_CALLS.with(Cell::get) - before_do,
            1,
            "expected exactly 1 vector stream pass for DivOnly"
        );
        assert_complex_close(&div_only, &div_ref, tol * 10.0);

        TEST_FOURIER_BUDGET_OVERRIDE.with(|b| b.set(None));
        assert_eq!(computed.cached_table_bytes(), 0);
    }

    #[test]
    fn regular_otf_single_pass_streaming_and_parity_f64() {
        for &(nlat, nlon) in &[(32, 64), (33, 64)] {
            for &s2n in &[false, true] {
                for &nt in &[1, 5] {
                    // Precomputed compact Fourier regime
                    check_regular_otf_case::<f64>(nlat, nlon, nt, s2n, None, 1e-11);
                    // Multi-tile window-local FFT regime (forces !precompute_fourier)
                    check_regular_otf_case::<f64>(nlat, nlon, nt, s2n, Some(1024), 1e-11);
                }
            }
        }
    }

    #[test]
    fn regular_otf_single_pass_streaming_and_parity_f32() {
        for &(nlat, nlon) in &[(32, 64), (33, 64)] {
            for &s2n in &[false, true] {
                for &nt in &[1, 5] {
                    check_regular_otf_case::<f32>(nlat, nlon, nt, s2n, None, 5e-4);
                    check_regular_otf_case::<f32>(nlat, nlon, nt, s2n, Some(1024), 5e-4);
                }
            }
        }
    }
}
