//! On-the-fly ("computed") spherical harmonic transforms for `FullGridEngine`.
//!
//! Extracted into its own module with `#[inline(never)]` entry points so the default `stored`
//! hot paths in `engine.rs` retain compact instruction-cache locality and minimal `.text` size.

use std::sync::Mutex;

use faer::Accum;
use num_complex::Complex;
use numpy::ndarray;
use rayon::prelude::*;

use spharm_math::otf::{rows_even_for_m, rows_odd_for_m, xnum_to_f64, FixedMState, GeometryTrig};
use spharm_math::regular_weights::{
    stream_regular_scalar_z_windowed, stream_regular_vector_zw_windowed,
};
use spharm_math::{GridType, ParityHarmonicTables};

use crate::engine::{FullGridEngine, TypedTables, VectorMode};
use crate::precision::ShtFloat;
use crate::spectral::spectral_offset;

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
        tri_blocks
            .par_iter_mut()
            .with_max_len(1)
            .for_each_init(init, body);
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
        e_active
            .par_chunks_mut(e_stride)
            .zip(o_active.par_chunks_mut(o_stride))
            .enumerate()
            .for_each_init(init, body);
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
    /// On-the-fly scalar spherical harmonic analysis (Step 3).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grdtospec_computed<T: TypedTables>(
        &self,
        tables: &ParityHarmonicTables<T>,
        f_even: &[T],
        f_odd: &[T],
        fe_m_stride: usize,
        fo_m_stride: usize,
        mmax: usize,
        ntrunc: usize,
        cols: usize,
        par_m: bool,
        tri_blocks: &mut [(usize, &mut [T])],
    ) {
        let imid = tables.imid;
        let imm1 = tables.imm1;
        let nlat = self.nlat;
        let max_rows_even = rows_even_for_m(0, ntrunc).max(1);

        if self.gridtype == GridType::Gaussian {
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
        } else {
            let window_m = regular_window_m(ntrunc, imid);
            stream_regular_scalar_z_windowed(
                nlat,
                ntrunc,
                mmax,
                &tables.colats_nh,
                window_m,
                |m_start, m_end, n_stride, z_buf| {
                    let tri_win = &mut tri_blocks[m_start..m_end];
                    let run_win_m =
                        |(z_blk, gemm_tmp): &mut (Vec<T>, Vec<T>),
                         (m, tri_m): &mut (usize, &mut [T])| {
                            let m = *m;
                            let m_off = (m - m_start) * n_stride * imid;
                            let buf_m = &z_buf[m_off..];
                            let ne = rows_even_for_m(m, ntrunc);
                            let fe_m = &f_even[m * fe_m_stride..m * fe_m_stride + imid * cols];
                            gemm_regular_parity(
                                ne, imid, imid, cols, m, 0, nlat, false, false, buf_m, fe_m, z_blk,
                                gemm_tmp, tri_m,
                            );
                            let no = rows_odd_for_m(m, ntrunc);
                            let fo_m = &f_odd[m * fo_m_stride..m * fo_m_stride + imm1 * cols];
                            gemm_regular_parity(
                                no, imm1, imid, cols, m, 1, nlat, false, false, buf_m, fo_m, z_blk,
                                gemm_tmp, tri_m,
                            );
                        };

                    exec_tri_m(
                        par_m,
                        tri_win,
                        &|| {
                            (
                                vec![T::ZERO; max_rows_even * imid],
                                vec![T::ZERO; max_rows_even * cols],
                            )
                        },
                        &run_win_m,
                    );
                },
            );
        }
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

    /// On-the-fly vector spherical harmonic analysis (Step 3).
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
        mmax: usize,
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
        let max_rows = rows_even_for_m(0, ntrunc)
            .max(rows_odd_for_m(0, ntrunc))
            .max(1);

        if self.gridtype == GridType::Gaussian {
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
        } else {
            let window_m = regular_window_m(ntrunc, imid);
            let tri_cell = Mutex::new(&mut *tri_blocks);
            stream_regular_vector_zw_windowed(
                nlat,
                ntrunc,
                mmax,
                &tables.colats_nh,
                window_m,
                |m_start, m_end, n_stride, v_buf| {
                    let mut guard = tri_cell
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let tri_win = &mut guard[m_start..m_end];
                    let run_v_win =
                        |(z_blk, gemm_tmp): &mut (Vec<T>, Vec<T>),
                         (m, tri_m): &mut (usize, &mut [T])| {
                            let m = *m;
                            let m_off = (m - m_start) * n_stride * imid;
                            let buf_m = &v_buf[m_off..];
                            let ne = rows_even_for_m(m, ntrunc);
                            let zve_m =
                                &rhs_zv_even[m * imm1_stride..m * imm1_stride + imm1 * cols];
                            gemm_regular_parity(
                                ne, imm1, imid, cols, m, 0, nlat, true, false, buf_m, zve_m, z_blk,
                                gemm_tmp, tri_m,
                            );
                            let no = rows_odd_for_m(m, ntrunc);
                            let zvo_m = &rhs_zv_odd[m * imid_stride..m * imid_stride + imid * cols];
                            gemm_regular_parity(
                                no, imid, imid, cols, m, 1, nlat, true, false, buf_m, zvo_m, z_blk,
                                gemm_tmp, tri_m,
                            );
                        };
                    exec_tri_m(
                        par_m,
                        tri_win,
                        &|| {
                            (
                                vec![T::ZERO; max_rows * imid],
                                vec![T::ZERO; max_rows * cols],
                            )
                        },
                        &run_v_win,
                    );
                },
                |m_start, m_end, n_stride, w_buf| {
                    let mut guard = tri_cell
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let tri_win = &mut guard[m_start..m_end];
                    let run_w_win =
                        |(z_blk, gemm_tmp): &mut (Vec<T>, Vec<T>),
                         (m, tri_m): &mut (usize, &mut [T])| {
                            let m = *m;
                            if m == 0 {
                                return;
                            }
                            let m_off = (m - m_start) * n_stride * imid;
                            let buf_m = &w_buf[m_off..];
                            let ne = rows_even_for_m(m, ntrunc);
                            let zwe_m =
                                &rhs_zw_even[m * imid_stride..m * imid_stride + imid * cols];
                            gemm_regular_parity(
                                ne, imid, imid, cols, m, 0, nlat, true, true, buf_m, zwe_m, z_blk,
                                gemm_tmp, tri_m,
                            );
                            let no = rows_odd_for_m(m, ntrunc);
                            let zwo_m = &rhs_zw_odd[m * imm1_stride..m * imm1_stride + imm1 * cols];
                            gemm_regular_parity(
                                no, imm1, imid, cols, m, 1, nlat, true, true, buf_m, zwo_m, z_blk,
                                gemm_tmp, tri_m,
                            );
                        };
                    exec_tri_m(
                        par_m,
                        tri_win,
                        &|| {
                            (
                                vec![T::ZERO; max_rows * imid],
                                vec![T::ZERO; max_rows * cols],
                            )
                        },
                        &run_w_win,
                    );
                },
            );
            let scale_tri_m = |(m, tri_m): &mut (usize, &mut [T])| {
                let m = *m;
                let d_count = ntrunc + 1 - m;
                for d in 0..d_count {
                    let n = m + d;
                    let row = &mut tri_m[d * cols..(d + 1) * cols];
                    if n == 0 || (n == nlat - 1 && m % 2 == 0) {
                        row.fill(T::ZERO);
                        continue;
                    }
                    let nf = n_factors[n];
                    match mode {
                        VectorMode::VrtDiv => {
                            for tk in 0..tile {
                                row[4 * tk] = -nf * row[4 * tk];
                                row[4 * tk + 1] = -nf * row[4 * tk + 1];
                                row[4 * tk + 2] = nf * row[4 * tk + 2];
                                row[4 * tk + 3] = nf * row[4 * tk + 3];
                            }
                        }
                        VectorMode::DivOnly => {
                            for v in row.iter_mut() {
                                *v = -nf * *v;
                            }
                        }
                        VectorMode::VrtOnly => {
                            for v in row.iter_mut() {
                                *v = nf * *v;
                            }
                        }
                    }
                }
            };
            exec_tri_m(par_m, tri_blocks, &|| (), &|_, blk| scale_tri_m(blk));
        }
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
