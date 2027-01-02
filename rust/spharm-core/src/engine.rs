//! Full-grid spherical harmonic engine: scalar and vector analysis/synthesis on regular
//! (equally spaced in colatitude, poles included) and Gaussian latitude-longitude grids.
//!
//! Derived from NCAR SPHEREPACK 3.2 (J. Adams and P. Swarztrauber), see LICENSE.spherepack.
//!
//! The public entry points of [`FullGridEngine`] correspond to the following SPHEREPACK
//! routines (all for the full sphere without equatorial symmetry, i.e. `isym = 0` / `ityp = 0`):
//!
//! - `grdtospec`: scalar analysis, Fortran `shaec`/`shaes` (regular grid) and
//!   `shagc`/`shags` (Gaussian grid).
//! - `spectogrd`: scalar synthesis, Fortran `shsec`/`shses` (regular) and `shsgc`/`shsgs` (Gaussian).
//! - `getvrtdivspec`: vector analysis, Fortran `vhaec`/`vhaes` (regular) and `vhagc`/`vhags`
//!   (Gaussian), followed by the conversion of `br, bi, cr, ci` to vorticity and divergence
//!   spectra performed by `twodtooned_vrtdiv.f`.
//! - `getuv`: vector synthesis, Fortran `vhsec`/`vhses` (regular) and `vhsgc`/`vhsgs` (Gaussian),
//!   preceded by the conversion of vorticity and divergence spectra to `br, bi, cr, ci`
//!   performed by `onedtotwod_vrtdiv.f`.
//!
//! Common algorithm (all four routines):
//!
//! - The grid is split about the equator into a symmetric part `ge(i,j) = g(i,j) + g(nlat+1-i,j)`
//!   and an antisymmetric part `go(i,j) = g(i,j) - g(nlat+1-i,j)` (analysis), or recombined as
//!   `g(i,j) = ge + go` and `g(nlat+1-i,j) = ge - go` (synthesis). Associated Legendre functions
//!   of degree `n` and order `m` are symmetric about the equator when `n - m` is even and
//!   antisymmetric when `n - m` is odd, so each `m` couples `ge` only to `n - m` even harmonics
//!   and `go` only to `n - m` odd harmonics (the `zfin(2, ...)`/`zfin(1, ...)` and
//!   `alin(2, ...)`/`alin(1, ...)` calls of the Fortran sources).
//! - A real FFT along longitude produces the Fourier coefficients for `m = 0, ..., mmax-1`, where
//!   `mmax = min(nlat, nlon/2 + 1)` for scalars and `mmax = min(nlat, (nlon+1)/2)` for vectors.
//! - A Legendre transform per zonal wavenumber `m` (a matrix product here) maps between
//!   Fourier coefficients on the half sphere and the `n = m, ..., ntrunc` spectral coefficients.
//!
//! Spectral layout: complex coefficients for one field are stored in a packed triangular array of
//! length `nmdim = (ntrunc+1)*(ntrunc+2)/2`, ordered by `m` first and then by `n = m, ..., ntrunc`,
//! with index `spectral_offset(m, ntrunc) + (n - m)`. The scalar coefficient equals
//! `0.5 * (a(m+1,n+1) + i*b(m+1,n+1))` (`scale = 0.5` in `twodtooned.f`).
//!
//! Difference from Fortran: grids are C-ordered `(nt, nlat, nlon)` with a batch dimension `nt`
//! instead of `g(idg, jdg, nt)`; all indexing is 0-based; routines are generic over `f32`/`f64`;
//! `realfft` plans (see `FftCache`) replace `hrfftf`/`hrfftb`; `faer` matrix products replace the
//! explicit `do` loops over `i` and `np1`; Legendre tables come from `spharm_math` instead of the
//! `wshaec`-style workspace arrays (`zfinit`, `zvinit`, `alin`, ...), so there are no `wsave`,
//! `work`, `lwork` or `ierror` arguments; `rayon` parallelism is used across fields and
//! zonal wavenumbers.
use std::sync::OnceLock;

use faer::linalg::matmul::matmul;
use faer::mat::{MatMut, MatRef};
use faer::{Accum, Par};
use num_complex::Complex;
use numpy::ndarray;
use spharm_math::parallel::{
    active_threads, par_chunks_mut, par_zip2_chunks_mut, par_zip4_chunks_mut,
    try_par_chunks_mut_init, try_par_slice_mut_init, try_par_zip2_chunks_mut_init,
    try_par_zip4_chunks_mut_init,
};

use spharm_math::otf::{rows_even_for_m, rows_odd_for_m};
use spharm_math::{GridType, ParityHarmonicTables, SpharmFloat};

use crate::fft::{run_c2r, run_r2c, FftCache};
use crate::otf_engine::{exec_eo_m, exec_tri_m, scale_vec_spec_row, UvSpecCtx};
use crate::precision::ShtFloat;
use crate::scratch::PrecisionScratchPools;
use crate::spectral::spectral_offset;

/// Upper bound on the number of fields (`nt` slices) processed together in one tile.
pub(crate) const MAX_TILE_SIZE: usize = 32;
/// Default scratch-memory budget in bytes (64 MiB) for analysis transforms so FFT writes stay
/// cache-friendly.
pub(crate) const MAX_ANALYSIS_SCRATCH_BYTES: usize = 64 * 1024 * 1024;
/// Compatibility alias for `otf_engine.rs` analysis scratch budget.
pub(crate) const MAX_SCRATCH_BYTES: usize = MAX_ANALYSIS_SCRATCH_BYTES;
/// Default scratch-memory budget in bytes (256 MiB) for synthesis transforms to maximize batched
/// GEMM throughput across high-resolution multi-level workloads.
pub(crate) const MAX_SYNTHESIS_SCRATCH_BYTES: usize = 256 * 1024 * 1024;
/// Environment variable name to override the analysis scratch budget (positive integer MiB).
const ANALYSIS_SCRATCH_ENV: &str = "SKYBORN_SPHARM_ANALYSIS_SCRATCH_MB";
/// Environment variable name to override the synthesis scratch budget (positive integer MiB).
const SYNTHESIS_SCRATCH_ENV: &str = "SKYBORN_SPHARM_SYNTHESIS_SCRATCH_MB";

/// Parses an optional positive MiB override string into bytes, falling back to `default_bytes`
/// if missing, invalid, zero, or overflowing.
#[inline]
fn parse_scratch_budget_mb(raw: Option<&str>, default_bytes: usize) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&mb| mb > 0)
        .and_then(|mb| mb.checked_mul(1024 * 1024))
        .unwrap_or(default_bytes)
}

/// Active analysis scratch budget in bytes, optionally overridden once via
/// `SKYBORN_SPHARM_ANALYSIS_SCRATCH_MB` (positive integer MiB).
#[inline]
pub(crate) fn analysis_scratch_budget_bytes() -> usize {
    static BUDGET: OnceLock<usize> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let raw = std::env::var(ANALYSIS_SCRATCH_ENV).ok();
        parse_scratch_budget_mb(raw.as_deref(), MAX_ANALYSIS_SCRATCH_BYTES)
    })
}

/// Active synthesis scratch budget in bytes, optionally overridden once via
/// `SKYBORN_SPHARM_SYNTHESIS_SCRATCH_MB` (positive integer MiB).
#[inline]
pub(crate) fn synthesis_scratch_budget_bytes() -> usize {
    static BUDGET: OnceLock<usize> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let raw = std::env::var(SYNTHESIS_SCRATCH_ENV).ok();
        parse_scratch_budget_mb(raw.as_deref(), MAX_SYNTHESIS_SCRATCH_BYTES)
    })
}
/// Work-size threshold (in array elements) above which tile loops run in parallel with `rayon`.
///
/// No direct Fortran counterpart (SPHEREPACK is serial).
pub const PAR_WORK_THRESHOLD: usize = 32_768;
/// Maximum allowed number of longitudes for a full latitude-longitude grid.
pub const MAX_NLON: usize = 65_536;
/// Maximum allowed number of latitudes for a full latitude-longitude grid.
pub const MAX_NLAT: usize = 32_768;
/// Maximum allowed grid points per horizontal plane (`nlat * nlon`).
///
/// Accommodates high-resolution atmospheric grids (such as T1279 and 4 km global grids) while
/// rejecting pathological dimensions that overflow index arithmetic or trigger unbounded output
/// allocations.
pub const MAX_GRID_POINTS: usize = 268_435_456;

/// Floating-point types (`f32`, `f64`) for which the `faer` matrix-product helpers are provided.
///
/// No direct Fortran counterpart. Difference from Fortran: the `do` loop nests of the form
/// `a(mp1,np1,k) = a(mp1,np1,k) + zb(i,np1,i3)*ge(i,j,k)` (analysis, `shaec1`) and
/// `ge(i,j,k) = ge(i,j,k) + a(mp1,np1,k)*pb(i,np1,i3)` (synthesis, `shsec1`) become single
/// matrix products over the Legendre table of each `m`.
pub trait FaerGemmFloat: ShtFloat + SpharmFloat {
    /// Row-major general matrix product `dst = (Replace) or (dst +=) lhs * rhs` with unit scale.
    ///
    /// - `dst`: `dst_nrows x dst_ncols`, row-major (leading elements of the slice are used).
    /// - `lhs`: `lhs_nrows x lhs_ncols`, row-major if `lhs_row_major` else column-major.
    /// - `rhs`: `rhs_nrows x rhs_ncols`, row-major.
    /// - `accum`: `Accum::Replace` overwrites `dst`, `Accum::Add` accumulates into it.
    ///
    /// If `dst` is empty or the inner dimension is zero, nothing is multiplied and `dst` is
    /// zero-filled only for `Accum::Replace`.
    fn faer_gemm(
        dst: &mut [Self],
        dst_nrows: usize,
        dst_ncols: usize,
        accum: Accum,
        lhs: &[Self],
        lhs_nrows: usize,
        lhs_ncols: usize,
        lhs_row_major: bool,
        rhs: &[Self],
        rhs_nrows: usize,
        rhs_ncols: usize,
    );

    /// Matrix product that skips the first `j0` columns of `p_blk` and the first `j0` rows of `rhs`.
    ///
    /// `dst (nrows x ncols) = (Replace) or (+=) p_blk[:, j0..stride] * rhs[j0..stride, :]`, with
    /// `p_blk` row-major `nrows x stride` and `rhs` row-major `stride x ncols`. With `j0 == 0` this is
    /// the plain `faer_gemm`; with `j0 >= stride` the product is empty and `dst` is zero-filled only
    /// for `Accum::Replace`. Not used by the routines in this file.
    fn faer_gemm_subcols(
        dst: &mut [Self],
        nrows: usize,
        ncols: usize,
        accum: Accum,
        p_blk: &[Self],
        stride: usize,
        rhs: &[Self],
        j0: usize,
    );

    /// Matrix product for synthesis skipping the first `j0` latitude rows:
    /// `dst[j0..stride, :] (=|+=) P^T[j0..stride, :] * rhs` where `p_blk` is row-major
    /// `(k_dim, stride)` (so `P^T` is column-major `(stride, k_dim)`), `rhs` is row-major
    /// `(k_dim, ncols)`, and `dst` is row-major `(stride, ncols)`. Rows `0..j0` of `dst` are
    /// untouched; if `j0 >= stride` or `k_dim == 0`, rows `j0..stride` are zero-filled only for
    /// `Accum::Replace`.
    #[allow(clippy::too_many_arguments)]
    fn faer_gemm_subrows_t(
        dst: &mut [Self],
        stride: usize,
        ncols: usize,
        accum: Accum,
        p_blk: &[Self],
        k_dim: usize,
        rhs: &[Self],
        j0: usize,
    );

    /// Matrix product writing into a column slice `dst[:, dst_col_offset..dst_col_offset + rhs_ncols]`
    /// of a row-major `(dst_nrows, dst_total_ncols)` matrix `dst`.
    #[allow(clippy::too_many_arguments)]
    fn faer_gemm_dst_subcols(
        dst: &mut [Self],
        dst_nrows: usize,
        dst_total_ncols: usize,
        dst_col_offset: usize,
        accum: Accum,
        p_blk: &[Self],
        k_dim: usize,
        rhs: &[Self],
        rhs_ncols: usize,
    );
}

// Implements `FaerGemmFloat` for a concrete float type using `faer::linalg::matmul::matmul` (sequential).
macro_rules! impl_faer_gemm {
    ($ty:ty) => {
        impl FaerGemmFloat for $ty {
            #[inline(never)]
            fn faer_gemm(
                dst: &mut [Self],
                dst_nrows: usize,
                dst_ncols: usize,
                accum: Accum,
                lhs: &[Self],
                lhs_nrows: usize,
                lhs_ncols: usize,
                lhs_row_major: bool,
                rhs: &[Self],
                rhs_nrows: usize,
                rhs_ncols: usize,
            ) {
                if dst_nrows == 0 || dst_ncols == 0 || lhs_ncols == 0 {
                    if matches!(accum, Accum::Replace) {
                        dst[..dst_nrows * dst_ncols].fill(Self::ZERO);
                    }
                    return;
                }
                let dst_mat = MatMut::from_row_major_slice_mut(
                    &mut dst[..dst_nrows * dst_ncols],
                    dst_nrows,
                    dst_ncols,
                );
                let lhs_mat = if lhs_row_major {
                    MatRef::from_row_major_slice(
                        &lhs[..lhs_nrows * lhs_ncols],
                        lhs_nrows,
                        lhs_ncols,
                    )
                } else {
                    MatRef::from_column_major_slice(
                        &lhs[..lhs_nrows * lhs_ncols],
                        lhs_nrows,
                        lhs_ncols,
                    )
                };
                let rhs_mat = MatRef::from_row_major_slice(
                    &rhs[..rhs_nrows * rhs_ncols],
                    rhs_nrows,
                    rhs_ncols,
                );
                matmul(dst_mat, accum, lhs_mat, rhs_mat, 1.0 as $ty, Par::Seq);
            }

            #[inline(never)]
            fn faer_gemm_subcols(
                dst: &mut [Self],
                nrows: usize,
                ncols: usize,
                accum: Accum,
                p_blk: &[Self],
                stride: usize,
                rhs: &[Self],
                j0: usize,
            ) {
                if j0 == 0 {
                    Self::faer_gemm(
                        dst, nrows, ncols, accum, p_blk, nrows, stride, true, rhs, stride, ncols,
                    );
                    return;
                }
                let active = stride.saturating_sub(j0);
                if active == 0 || nrows == 0 || ncols == 0 {
                    if matches!(accum, Accum::Replace) && nrows > 0 && ncols > 0 {
                        dst[..nrows * ncols].fill(Self::ZERO);
                    }
                    return;
                }
                let p_mat = MatRef::from_row_major_slice(&p_blk[..nrows * stride], nrows, stride);
                let p_sub = p_mat.subcols(j0, active);
                let r_mat = MatRef::from_row_major_slice(&rhs[..stride * ncols], stride, ncols);
                let r_sub = r_mat.subrows(j0, active);
                let d_mat =
                    MatMut::from_row_major_slice_mut(&mut dst[..nrows * ncols], nrows, ncols);
                matmul(d_mat, accum, p_sub, r_sub, 1.0 as $ty, Par::Seq);
            }

            #[inline(never)]
            fn faer_gemm_subrows_t(
                dst: &mut [Self],
                stride: usize,
                ncols: usize,
                accum: Accum,
                p_blk: &[Self],
                k_dim: usize,
                rhs: &[Self],
                j0: usize,
            ) {
                if j0 == 0 {
                    Self::faer_gemm(
                        dst, stride, ncols, accum, p_blk, stride, k_dim, false, rhs, k_dim, ncols,
                    );
                    return;
                }
                let active = stride.saturating_sub(j0);
                if active == 0 || k_dim == 0 || ncols == 0 {
                    if matches!(accum, Accum::Replace) && active > 0 && ncols > 0 {
                        dst[j0 * ncols..stride * ncols].fill(Self::ZERO);
                    }
                    return;
                }
                let p_mat =
                    MatRef::from_column_major_slice(&p_blk[..k_dim * stride], stride, k_dim);
                let p_sub = p_mat.subrows(j0, active);
                let r_mat = MatRef::from_row_major_slice(&rhs[..k_dim * ncols], k_dim, ncols);
                let d_mat = MatMut::from_row_major_slice_mut(
                    &mut dst[j0 * ncols..stride * ncols],
                    active,
                    ncols,
                );
                matmul(d_mat, accum, p_sub, r_mat, 1.0 as $ty, Par::Seq);
            }

            #[inline(never)]
            fn faer_gemm_dst_subcols(
                dst: &mut [Self],
                dst_nrows: usize,
                dst_total_ncols: usize,
                dst_col_offset: usize,
                accum: Accum,
                p_blk: &[Self],
                k_dim: usize,
                rhs: &[Self],
                rhs_ncols: usize,
            ) {
                if dst_nrows == 0 || k_dim == 0 || rhs_ncols == 0 {
                    return;
                }
                let d_mat = MatMut::from_row_major_slice_mut(
                    &mut dst[..dst_nrows * dst_total_ncols],
                    dst_nrows,
                    dst_total_ncols,
                );
                let d_sub = d_mat.subcols_mut(dst_col_offset, rhs_ncols);
                let p_mat =
                    MatRef::from_column_major_slice(&p_blk[..k_dim * dst_nrows], dst_nrows, k_dim);
                let r_mat =
                    MatRef::from_row_major_slice(&rhs[..k_dim * rhs_ncols], k_dim, rhs_ncols);
                matmul(d_sub, accum, p_mat, r_mat, 1.0 as $ty, Par::Seq);
            }
        }
    };
}

// Instantiate the GEMM helpers for single and double precision (SPHEREPACK single/double variants).
impl_faer_gemm!(f32);
impl_faer_gemm!(f64);

/// Add small padding when an inner matrix stride is a power-of-2 multiple >= 64 to avoid L1/L2 cache-set conflict misses.
#[inline]
pub(crate) fn padded_stride(s: usize) -> usize {
    if s >= 64 && (s & 63) == 0 {
        s + 8
    } else {
        s
    }
}

/// Partition a packed triangular workspace of length `>= nmdim * cols` into per-wavenumber mutable slices `(m, slice_of_len_(ntrunc + 1 - m)*cols)`.
pub(crate) fn split_triangular_mut<T>(
    buf: &mut [T],
    mmax: usize,
    ntrunc: usize,
    cols: usize,
) -> Vec<(usize, &mut [T])> {
    let mut blocks = Vec::with_capacity(mmax);
    let mut rem = buf;
    for m in 0..mmax {
        let len = (ntrunc + 1 - m) * cols;
        let (head, tail) = rem.split_at_mut(len);
        blocks.push((m, head));
        rem = tail;
    }
    blocks
}

/// Fold northern/southern hemisphere rows of a scalar batch tile (`start..start+tile`), run real-to-complex
/// longitude FFTs, and store Fourier modes `m_start..m_end` into `fft_even_ki` and `fft_odd_ki`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold_fft_scalar_tile<T: TypedTables>(
    r2c: &dyn realfft::RealToComplex<T>,
    scratch_len: usize,
    grid: &ndarray::ArrayView3<'_, T>,
    start: usize,
    tile: usize,
    nlat: usize,
    nlon: usize,
    imid: usize,
    imm1: usize,
    m_start: usize,
    m_end: usize,
    has_nyquist: bool,
    south_to_north: bool,
    is_gaussian: bool,
    inv_nlon: T,
    weights_scale: &[T],
    fft_even_ki: &mut [Complex<T>],
    fft_odd_ki: &mut [Complex<T>],
) -> Result<(), String> {
    let w_m = m_end - m_start;
    if tile == 0 || w_m == 0 {
        return Ok(());
    }
    let nfreq = nlon / 2 + 1;
    let is_odd_nlat = nlat % 2 == 1;
    let contiguous = grid.as_slice();
    let nthreads = active_threads();
    let work_elems = tile * nlat * nlon;

    let fold_row_pair = |k: usize,
                         i: usize,
                         real_e: &mut [T],
                         real_o: &mut [T],
                         cpx_buf: &mut [Complex<T>],
                         scratch: &mut [Complex<T>],
                         fe_row: &mut [Complex<T>],
                         fo_row: &mut [Complex<T>]|
     -> Result<(), String> {
        let r_n = if south_to_north { nlat - 1 - i } else { i };
        let r_s = if south_to_north { i } else { nlat - 1 - i };
        let scale = if is_gaussian {
            weights_scale[i]
        } else {
            inv_nlon
        };
        if let Some(sl) = contiguous {
            let base_n = (k * nlat + r_n) * nlon;
            let base_s = (k * nlat + r_s) * nlon;
            let row_n = &sl[base_n..base_n + nlon];
            let row_s = &sl[base_s..base_s + nlon];
            for j in 0..nlon {
                let vn = row_n[j];
                let vs = row_s[j];
                real_e[j] = (vn + vs) * scale;
                real_o[j] = (vn - vs) * scale;
            }
        } else {
            for j in 0..nlon {
                let vn = grid[[k, r_n, j]];
                let vs = grid[[k, r_s, j]];
                real_e[j] = (vn + vs) * scale;
                real_o[j] = (vn - vs) * scale;
            }
        }
        run_r2c(r2c, real_e, cpx_buf, scratch, "realfft r2c failed")?;
        if has_nyquist {
            cpx_buf[nlon / 2] = Complex::new(cpx_buf[nlon / 2].re * T::HALF, T::ZERO);
        }
        fe_row.copy_from_slice(&cpx_buf[m_start..m_end]);

        run_r2c(r2c, real_o, cpx_buf, scratch, "realfft r2c failed")?;
        if has_nyquist {
            cpx_buf[nlon / 2] = Complex::new(cpx_buf[nlon / 2].re * T::HALF, T::ZERO);
        }
        fo_row.copy_from_slice(&cpx_buf[m_start..m_end]);
        Ok(())
    };

    let fold_eq_row = |k: usize,
                       real_e: &mut [T],
                       cpx_buf: &mut [Complex<T>],
                       scratch: &mut [Complex<T>],
                       fe_k: &mut [Complex<T>]|
     -> Result<(), String> {
        let i = imid - 1;
        let r_eq = imid - 1;
        let scale = if is_gaussian {
            weights_scale[i]
        } else {
            inv_nlon
        };
        if let Some(sl) = contiguous {
            let base_eq = (k * nlat + r_eq) * nlon;
            let row_eq = &sl[base_eq..base_eq + nlon];
            for j in 0..nlon {
                real_e[j] = row_eq[j] * scale;
            }
        } else {
            for j in 0..nlon {
                real_e[j] = grid[[k, r_eq, j]] * scale;
            }
        }
        run_r2c(r2c, real_e, cpx_buf, scratch, "realfft r2c failed")?;
        if has_nyquist {
            cpx_buf[nlon / 2] = Complex::new(cpx_buf[nlon / 2].re * T::HALF, T::ZERO);
        }
        fe_k[i * w_m..(i + 1) * w_m].copy_from_slice(&cpx_buf[m_start..m_end]);
        Ok(())
    };

    let init_fft_scratch = || {
        (
            vec![T::ZERO; nlon],
            vec![T::ZERO; nlon],
            vec![T::complex_zero(); nfreq],
            vec![T::complex_zero(); scratch_len],
        )
    };

    if work_elems >= PAR_WORK_THRESHOLD {
        if tile >= nthreads || tile >= 8 {
            try_par_zip2_chunks_mut_init(
                &mut fft_even_ki[..tile * imid * w_m],
                imid * w_m,
                &mut fft_odd_ki[..tile * imm1 * w_m],
                imm1 * w_m,
                init_fft_scratch,
                |st, tk, fe_k, fo_k| {
                    let k = start + tk;
                    let (real_e, real_o, cpx_buf, scratch) = st;
                    for i in 0..imm1 {
                        fold_row_pair(
                            k,
                            i,
                            real_e,
                            real_o,
                            cpx_buf,
                            scratch,
                            &mut fe_k[i * w_m..(i + 1) * w_m],
                            &mut fo_k[i * w_m..(i + 1) * w_m],
                        )?;
                    }
                    if is_odd_nlat {
                        fold_eq_row(k, real_e, cpx_buf, scratch, fe_k)?;
                    }
                    Ok(())
                },
            )?;
        } else {
            for tk in 0..tile {
                let k = start + tk;
                let fe_k = &mut fft_even_ki[tk * imid * w_m..(tk + 1) * imid * w_m];
                let fo_k = &mut fft_odd_ki[tk * imm1 * w_m..(tk + 1) * imm1 * w_m];
                try_par_zip2_chunks_mut_init(
                    &mut fe_k[..imm1 * w_m],
                    w_m,
                    &mut fo_k[..imm1 * w_m],
                    w_m,
                    init_fft_scratch,
                    |st, i, fe_row, fo_row| {
                        let (real_e, real_o, cpx_buf, scratch) = st;
                        fold_row_pair(k, i, real_e, real_o, cpx_buf, scratch, fe_row, fo_row)
                    },
                )?;
                if is_odd_nlat {
                    let (mut real_e, _, mut cpx_buf, mut scratch) = init_fft_scratch();
                    fold_eq_row(k, &mut real_e, &mut cpx_buf, &mut scratch, fe_k)?;
                }
            }
        }
    } else {
        let (mut real_e, mut real_o, mut cpx_buf, mut scratch) = init_fft_scratch();
        for tk in 0..tile {
            let k = start + tk;
            let fe_k = &mut fft_even_ki[tk * imid * w_m..(tk + 1) * imid * w_m];
            let fo_k = &mut fft_odd_ki[tk * imm1 * w_m..(tk + 1) * imm1 * w_m];
            for i in 0..imm1 {
                fold_row_pair(
                    k,
                    i,
                    &mut real_e,
                    &mut real_o,
                    &mut cpx_buf,
                    &mut scratch,
                    &mut fe_k[i * w_m..(i + 1) * w_m],
                    &mut fo_k[i * w_m..(i + 1) * w_m],
                )?;
            }
            if is_odd_nlat {
                fold_eq_row(k, &mut real_e, &mut cpx_buf, &mut scratch, fe_k)?;
            }
        }
    }
    Ok(())
}

/// Fold northern/southern hemisphere rows of a vector batch tile (`start..start+tile`), run real-to-complex
/// longitude FFTs, and store Fourier modes `m_start..m_end` into `ve_ki`, `vo_ki`, `we_ki`, `wo_ki`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold_fft_vector_tile<T: TypedTables>(
    r2c: &dyn realfft::RealToComplex<T>,
    scratch_len: usize,
    ugrid: &ndarray::ArrayView3<'_, T>,
    vgrid: &ndarray::ArrayView3<'_, T>,
    start: usize,
    tile: usize,
    nlat: usize,
    nlon: usize,
    imid: usize,
    imm1: usize,
    m_start: usize,
    m_end: usize,
    south_to_north: bool,
    is_gaussian: bool,
    inv_nlon: T,
    weights_scale: &[T],
    ve_ki: &mut [Complex<T>],
    vo_ki: &mut [Complex<T>],
    we_ki: &mut [Complex<T>],
    wo_ki: &mut [Complex<T>],
) -> Result<(), String> {
    let w_m = m_end - m_start;
    if tile == 0 || w_m == 0 {
        return Ok(());
    }
    let nfreq = nlon / 2 + 1;
    let is_odd_nlat = nlat % 2 == 1;
    let u_contig = ugrid.as_slice();
    let v_contig = vgrid.as_slice();
    let nthreads = active_threads();
    let work_elems = tile * nlat * nlon;

    let init_vec_fft = || {
        (
            vec![T::ZERO; nlon],
            vec![T::ZERO; nlon],
            vec![T::ZERO; nlon],
            vec![T::ZERO; nlon],
            vec![T::complex_zero(); nfreq],
            vec![T::complex_zero(); scratch_len],
        )
    };

    let fold_vec_pair = |k: usize,
                         i: usize,
                         r_ve: &mut [T],
                         r_vo: &mut [T],
                         r_we: &mut [T],
                         r_wo: &mut [T],
                         cpx_buf: &mut [Complex<T>],
                         scratch: &mut [Complex<T>],
                         ve_row: &mut [Complex<T>],
                         vo_row: &mut [Complex<T>],
                         we_row: &mut [Complex<T>],
                         wo_row: &mut [Complex<T>]|
     -> Result<(), String> {
        let r_n = if south_to_north { nlat - 1 - i } else { i };
        let r_s = if south_to_north { i } else { nlat - 1 - i };
        let scale = if is_gaussian {
            weights_scale[i]
        } else {
            inv_nlon
        };
        if let (Some(usl), Some(vsl)) = (u_contig, v_contig) {
            let bu_n = (k * nlat + r_n) * nlon;
            let bu_s = (k * nlat + r_s) * nlon;
            let u_n = &usl[bu_n..bu_n + nlon];
            let u_s = &usl[bu_s..bu_s + nlon];
            let v_n = &vsl[bu_n..bu_n + nlon];
            let v_s = &vsl[bu_s..bu_s + nlon];
            for j in 0..nlon {
                let vn = -v_n[j];
                let vs = -v_s[j];
                let wn = u_n[j];
                let ws = u_s[j];
                r_ve[j] = (vn + vs) * scale;
                r_vo[j] = (vn - vs) * scale;
                r_we[j] = (wn + ws) * scale;
                r_wo[j] = (wn - ws) * scale;
            }
        } else {
            for j in 0..nlon {
                let vn = -vgrid[[k, r_n, j]];
                let vs = -vgrid[[k, r_s, j]];
                let wn = ugrid[[k, r_n, j]];
                let ws = ugrid[[k, r_s, j]];
                r_ve[j] = (vn + vs) * scale;
                r_vo[j] = (vn - vs) * scale;
                r_we[j] = (wn + ws) * scale;
                r_wo[j] = (wn - ws) * scale;
            }
        }
        run_r2c(r2c, r_ve, cpx_buf, scratch, "r2c ve failed")?;
        ve_row.copy_from_slice(&cpx_buf[m_start..m_end]);

        run_r2c(r2c, r_vo, cpx_buf, scratch, "r2c vo failed")?;
        vo_row.copy_from_slice(&cpx_buf[m_start..m_end]);

        run_r2c(r2c, r_we, cpx_buf, scratch, "r2c we failed")?;
        we_row.copy_from_slice(&cpx_buf[m_start..m_end]);

        run_r2c(r2c, r_wo, cpx_buf, scratch, "r2c wo failed")?;
        wo_row.copy_from_slice(&cpx_buf[m_start..m_end]);
        Ok(())
    };

    let fold_vec_eq = |k: usize,
                       r_ve: &mut [T],
                       r_we: &mut [T],
                       cpx_buf: &mut [Complex<T>],
                       scratch: &mut [Complex<T>],
                       ve_k: &mut [Complex<T>],
                       we_k: &mut [Complex<T>]|
     -> Result<(), String> {
        let i = imid - 1;
        let scale = if is_gaussian {
            weights_scale[i]
        } else {
            inv_nlon
        };
        if let (Some(usl), Some(vsl)) = (u_contig, v_contig) {
            let b = (k * nlat + i) * nlon;
            let u_eq = &usl[b..b + nlon];
            let v_eq = &vsl[b..b + nlon];
            for j in 0..nlon {
                r_ve[j] = -v_eq[j] * scale;
                r_we[j] = u_eq[j] * scale;
            }
        } else {
            for j in 0..nlon {
                r_ve[j] = -vgrid[[k, i, j]] * scale;
                r_we[j] = ugrid[[k, i, j]] * scale;
            }
        }
        run_r2c(r2c, r_ve, cpx_buf, scratch, "r2c ve eq failed")?;
        ve_k[i * w_m..(i + 1) * w_m].copy_from_slice(&cpx_buf[m_start..m_end]);

        run_r2c(r2c, r_we, cpx_buf, scratch, "r2c we eq failed")?;
        we_k[i * w_m..(i + 1) * w_m].copy_from_slice(&cpx_buf[m_start..m_end]);
        Ok(())
    };

    if work_elems >= PAR_WORK_THRESHOLD {
        if tile >= nthreads || tile >= 8 {
            try_par_zip4_chunks_mut_init(
                &mut ve_ki[..tile * imid * w_m],
                imid * w_m,
                &mut vo_ki[..tile * imm1 * w_m],
                imm1 * w_m,
                &mut we_ki[..tile * imid * w_m],
                imid * w_m,
                &mut wo_ki[..tile * imm1 * w_m],
                imm1 * w_m,
                init_vec_fft,
                |st, tk, ve_k, vo_k, we_k, wo_k| {
                    let k = start + tk;
                    let (r_ve, r_vo, r_we, r_wo, cpx_buf, scratch) = st;
                    for i in 0..imm1 {
                        fold_vec_pair(
                            k,
                            i,
                            r_ve,
                            r_vo,
                            r_we,
                            r_wo,
                            cpx_buf,
                            scratch,
                            &mut ve_k[i * w_m..(i + 1) * w_m],
                            &mut vo_k[i * w_m..(i + 1) * w_m],
                            &mut we_k[i * w_m..(i + 1) * w_m],
                            &mut wo_k[i * w_m..(i + 1) * w_m],
                        )?;
                    }
                    if is_odd_nlat {
                        fold_vec_eq(k, r_ve, r_we, cpx_buf, scratch, ve_k, we_k)?;
                    }
                    Ok(())
                },
            )?;
        } else {
            for tk in 0..tile {
                let k = start + tk;
                let ve_k = &mut ve_ki[tk * imid * w_m..(tk + 1) * imid * w_m];
                let vo_k = &mut vo_ki[tk * imm1 * w_m..(tk + 1) * imm1 * w_m];
                let we_k = &mut we_ki[tk * imid * w_m..(tk + 1) * imid * w_m];
                let wo_k = &mut wo_ki[tk * imm1 * w_m..(tk + 1) * imm1 * w_m];
                try_par_zip4_chunks_mut_init(
                    &mut ve_k[..imm1 * w_m],
                    w_m,
                    &mut vo_k[..imm1 * w_m],
                    w_m,
                    &mut we_k[..imm1 * w_m],
                    w_m,
                    &mut wo_k[..imm1 * w_m],
                    w_m,
                    init_vec_fft,
                    |st, i, ve_r, vo_r, we_r, wo_r| {
                        let (r_ve, r_vo, r_we, r_wo, cpx_buf, scratch) = st;
                        fold_vec_pair(
                            k, i, r_ve, r_vo, r_we, r_wo, cpx_buf, scratch, ve_r, vo_r, we_r, wo_r,
                        )
                    },
                )?;
                if is_odd_nlat {
                    let (mut r_ve, _, mut r_we, _, mut cpx_buf, mut scratch) = init_vec_fft();
                    fold_vec_eq(
                        k,
                        &mut r_ve,
                        &mut r_we,
                        &mut cpx_buf,
                        &mut scratch,
                        ve_k,
                        we_k,
                    )?;
                }
            }
        }
    } else {
        let (mut r_ve, mut r_vo, mut r_we, mut r_wo, mut cpx_buf, mut scratch) = init_vec_fft();
        for tk in 0..tile {
            let k = start + tk;
            let ve_k = &mut ve_ki[tk * imid * w_m..(tk + 1) * imid * w_m];
            let vo_k = &mut vo_ki[tk * imm1 * w_m..(tk + 1) * imm1 * w_m];
            let we_k = &mut we_ki[tk * imid * w_m..(tk + 1) * imid * w_m];
            let wo_k = &mut wo_ki[tk * imm1 * w_m..(tk + 1) * imm1 * w_m];
            for i in 0..imm1 {
                fold_vec_pair(
                    k,
                    i,
                    &mut r_ve,
                    &mut r_vo,
                    &mut r_we,
                    &mut r_wo,
                    &mut cpx_buf,
                    &mut scratch,
                    &mut ve_k[i * w_m..(i + 1) * w_m],
                    &mut vo_k[i * w_m..(i + 1) * w_m],
                    &mut we_k[i * w_m..(i + 1) * w_m],
                    &mut wo_k[i * w_m..(i + 1) * w_m],
                )?;
            }
            if is_odd_nlat {
                fold_vec_eq(
                    k,
                    &mut r_ve,
                    &mut r_we,
                    &mut cpx_buf,
                    &mut scratch,
                    ve_k,
                    we_k,
                )?;
            }
        }
    }
    Ok(())
}

/// Number of fields to process per tile so that scratch memory stays within `max_scratch_bytes`.
///
/// - `per_field_bytes`: estimated tile-scoped scratch bytes needed per field.
/// - `nt`: total number of fields (the third index `k = 1, ..., nt` of the Fortran arrays).
/// - `max_scratch_bytes`: scratch-memory budget in bytes.
///
/// Returns `0` if `nt == 0`, otherwise `min(nt, clamp(max_scratch_bytes / per_field_bytes, 1, 32))`.
///
/// No direct Fortran counterpart. Difference from Fortran: `shaec` and friends hold all `nt`
/// fields in `work` (sized by `lwork`), whereas here the batch is tiled to bound memory.
#[inline]
pub fn compute_tile_size_with_budget(
    per_field_bytes: usize,
    nt: usize,
    max_scratch_bytes: usize,
) -> usize {
    if nt == 0 {
        return 0;
    }
    let cap = (max_scratch_bytes / per_field_bytes.max(1)).clamp(1, MAX_TILE_SIZE);
    cap.min(nt)
}

/// Number of fields to process per tile under the default analysis scratch budget.
///
/// - `per_field_bytes`: estimated scratch bytes needed per field.
/// - `nt`: total number of fields (the third index `k = 1, ..., nt` of the Fortran arrays).
///
/// Returns `0` if `nt == 0`, otherwise `min(nt, clamp(budget / per_field_bytes, 1, 32))`.
///
/// No direct Fortran counterpart. Difference from Fortran: `shaec` and friends hold all `nt`
/// fields in `work` (sized by `lwork`), whereas here the batch is tiled to bound memory.
#[inline]
pub fn compute_tile_size(per_field_bytes: usize, nt: usize) -> usize {
    compute_tile_size_with_budget(per_field_bytes, nt, analysis_scratch_budget_bytes())
}

/// Tile-scoped scratch bytes per field for scalar analysis (`grdtospec`):
/// `f_even` + `f_odd` (`2 * mmax * (imid + imm1)`), `fft_even_ki` + `fft_odd_ki`
/// (`2 * mmax * (imid + imm1)`), and `spec_tri` (`2 * spec_len`).
#[inline]
pub(crate) fn scalar_analysis_per_field_bytes(
    mmax: usize,
    imid: usize,
    imm1: usize,
    spec_len: usize,
    elem_bytes: usize,
) -> usize {
    4usize
        .saturating_mul(mmax)
        .saturating_mul(imid.saturating_add(imm1))
        .saturating_add(2usize.saturating_mul(spec_len))
        .saturating_mul(elem_bytes)
}

/// Tile-scoped scratch bytes per field for scalar synthesis (`spectogrd_batch`):
/// `f_even` + `f_odd` (`2 * mmax * (imid + imm1) * nfields_per_k`).
#[inline]
pub(crate) fn scalar_synthesis_per_field_bytes(
    mmax: usize,
    imid: usize,
    imm1: usize,
    nfields_per_k: usize,
    elem_bytes: usize,
) -> usize {
    2usize
        .saturating_mul(mmax)
        .saturating_mul(imid.saturating_add(imm1))
        .saturating_mul(nfields_per_k)
        .saturating_mul(elem_bytes)
}

/// Tile-scoped scratch bytes per field for vector analysis (`getvrtdivspec`):
/// 4 complex FFT-output buffers (`4 * mmax * (imid + imm1)`), 4 RHS buffers
/// (`2 * col_mult * mmax * (imid + imm1)`), and `spec_tri` (`col_mult * spec_len`).
#[inline]
pub(crate) fn vector_analysis_per_field_bytes(
    mmax: usize,
    imid: usize,
    imm1: usize,
    spec_len: usize,
    col_mult: usize,
    elem_bytes: usize,
) -> usize {
    let parity_mult = 4usize.saturating_add(2usize.saturating_mul(col_mult));
    parity_mult
        .saturating_mul(mmax)
        .saturating_mul(imid.saturating_add(imm1))
        .saturating_add(col_mult.saturating_mul(spec_len))
        .saturating_mul(elem_bytes)
}

/// Tile-scoped scratch bytes per field for full-grid vector synthesis (`getuv_or_grad_batch`):
/// `vw_e_buf` + `vw_o_buf` (`col_mult * mmax * (imid + imm1) * nfields_per_k`).
#[inline]
fn full_vector_synthesis_per_field_bytes(
    mmax: usize,
    imid: usize,
    imm1: usize,
    col_mult: usize,
    nfields_per_k: usize,
    elem_bytes: usize,
) -> usize {
    col_mult
        .saturating_mul(mmax)
        .saturating_mul(imid.saturating_add(imm1))
        .saturating_mul(nfields_per_k)
        .saturating_mul(elem_bytes)
}

/// Which vector spectra `getvrtdivspec` and `getuv` compute or use.
///
/// Corresponds to the `ityp` option of `vhaec`/`vhsec` for the full sphere without equatorial
/// symmetry: `ityp = 0` (`VrtDiv`, both `b` and `c` coefficients), `ityp = 1` (`DivOnly`, the
/// `cr, ci` coefficients are zero/skipped) and `ityp = 2` (`VrtOnly`, the `br, bi` coefficients
/// are zero/skipped). The symmetric options `ityp = 3, ..., 8` are not implemented here.
///
/// Fortran: vhaec.f / vhaec (parameter `ityp`), vhsec.f / vhsec (parameter `ityp`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorMode {
    /// Both divergence (`br, bi`) and vorticity (`cr, ci`) coefficients (`ityp = 0`).
    VrtDiv,
    /// Vorticity only (`cr, ci`); the divergence (`br, bi`) part is skipped (`ityp = 2` style).
    VrtOnly,
    /// Divergence only (`br, bi`); the vorticity (`cr, ci`) part is skipped (`ityp = 1` style).
    DivOnly,
}

/// Spherical harmonic transform engine for one full lat-lon grid geometry.
///
/// Holds the grid geometry (`nlon`, `nlat`, `gridtype`), the sphere radius used by the vector
/// routines, and lazily built per-precision Legendre tables and FFT plans, which play the role of
/// the initialized workspace arrays `wshaec`, `wshsec`, `wvhaec`, `wvhsec`, ... of SPHEREPACK
/// (created by `shaeci`, `shseci`, `vhaeci`, `vhseci` and their Gaussian counterparts).
///
/// Difference from Fortran: tables are created on first use instead of by explicit `*i`
/// initialization routines, and are cached for both `f32` and `f64`.
pub struct FullGridEngine {
    /// Number of distinct longitude points (Fortran `nlon`), at least 4.
    pub nlon: usize,
    /// Number of grid points in colatitude on the full sphere (Fortran `nlat`), at least 3.
    pub nlat: usize,
    /// Sphere radius used to scale vorticity/divergence spectra (`rsphere` in `twodtooned_vrtdiv.f`).
    pub rsphere: f64,
    /// Latitude grid: regular (equally spaced, `shaec`/`shaes` family) or Gaussian (`shagc`/`shags` family).
    pub gridtype: GridType,
    /// Legendre function strategy requested by the caller: `"stored"` (cached parity tables) or
    /// `"computed"` (on-the-fly polar-safe recurrence / windowed regular Clenshaw-Curtis weights).
    pub legfunc: String,
    /// Maximum spherical harmonic degree permitted by this engine (`<= nlat - 1`).
    pub max_ntrunc: usize,
    /// Lazily built single-precision parity-split Legendre tables.
    tables_f32: OnceLock<Result<ParityHarmonicTables<f32>, String>>,
    /// Lazily built double-precision parity-split Legendre tables.
    tables_f64: OnceLock<Result<ParityHarmonicTables<f64>, String>>,
    /// Real FFT plan cache for single precision (replaces `hrffti` workspace).
    fft_f32: FftCache<f32>,
    /// Real FFT plan cache for double precision (replaces `hrffti` workspace).
    fft_f64: FftCache<f64>,
    /// Thread-safe per-precision pools of reusable tile scratch workspaces.
    scratch: PrecisionScratchPools,
}

/// Transform methods of the engine: scalar analysis/synthesis and vector analysis/synthesis.
///
/// See the module documentation for the shared algorithm and the correspondence with the
/// SPHEREPACK routines.
impl FullGridEngine {
    /// Create an engine for an `nlat x nlon` grid after validating the geometry.
    ///
    /// - `nlon`: number of longitudes, must be at least 4 (`ierror = 2` in `shaec`).
    /// - `nlat`: number of colatitudes including the poles (regular) or Gaussian points, must be at
    ///   least 3 (`ierror = 1` in `shaec`).
    /// - `rsphere`: sphere radius, must be positive and finite.
    /// - `gridtype`: `GridType::Regular` or `GridType::Gaussian`.
    /// - `legfunc`: `"stored"` (cached parity tables) or `"computed"` (on-the-fly transforms with
    ///   zero persistent table storage).
    /// - `max_ntrunc`: optional maximum degree (`<= nlat - 1`); defaults to `nlat - 1`.
    ///
    /// Returns an error string instead of the Fortran `ierror` codes when a check fails.
    ///
    /// Fortran: shaec.f / shaec, shaeci (`ierror` 1 and 2 checks on `nlat` and `nlon`)
    ///
    /// Difference from Fortran: `vhaec` accepts `nlon >= 1` (axisymmetric case `nlon = 1`), whereas
    /// this engine requires `nlon >= 4` for all transforms; no workspace is allocated here.
    pub fn new(
        nlon: usize,
        nlat: usize,
        rsphere: f64,
        gridtype: GridType,
        legfunc: String,
        max_ntrunc: Option<usize>,
    ) -> Result<Self, String> {
        if nlon < 4 {
            return Err(format!("nlon must be >= 4, got {nlon}"));
        }
        if nlon > MAX_NLON {
            return Err(format!("nlon must be <= {MAX_NLON}, got {nlon}"));
        }
        if nlat < 3 {
            return Err(format!("nlat must be >= 3, got {nlat}"));
        }
        if nlat > MAX_NLAT {
            return Err(format!("nlat must be <= {MAX_NLAT}, got {nlat}"));
        }
        let plane = nlat.checked_mul(nlon).ok_or_else(|| {
            format!("grid size nlat * nlon overflows usize for nlat={nlat}, nlon={nlon}")
        })?;
        if plane > MAX_GRID_POINTS {
            return Err(format!(
                "grid size nlat * nlon ({plane}) must be <= {MAX_GRID_POINTS} (nlat={nlat}, nlon={nlon})"
            ));
        }
        if !(rsphere > 0.0) || !rsphere.is_finite() {
            return Err(format!("rsphere must be positive, got {rsphere}"));
        }
        if legfunc != "stored" && legfunc != "computed" {
            return Err(format!(
                "legfunc must be 'stored' or 'computed', got '{legfunc}'"
            ));
        }
        let max_ntrunc = max_ntrunc.unwrap_or(nlat - 1);
        if max_ntrunc >= nlat {
            return Err(format!(
                "max_ntrunc must be <= nlat - 1 ({}), got {max_ntrunc}",
                nlat - 1
            ));
        }
        Ok(Self {
            nlon,
            nlat,
            rsphere,
            gridtype,
            legfunc,
            max_ntrunc,
            tables_f32: OnceLock::new(),
            tables_f64: OnceLock::new(),
            fft_f32: FftCache::new(),
            fft_f64: FftCache::new(),
            scratch: PrecisionScratchPools::new(),
        })
    }

    /// Return `true` when the engine computes associated Legendre functions on the fly.
    #[inline]
    pub fn is_computed(&self) -> bool {
        self.legfunc == "computed"
    }

    /// Total heap bytes currently allocated by cached scalar and vector parity tables.
    pub fn cached_table_bytes(&self) -> usize {
        self.tables_f32
            .get()
            .and_then(|r| r.as_ref().ok())
            .map_or(0, |t| t.cached_table_bytes())
            + self
                .tables_f64
                .get()
                .and_then(|r| r.as_ref().ok())
                .map_or(0, |t| t.cached_table_bytes())
    }

    /// Typed access to the lazily built parity-split Legendre tables (scalar and vector) for `T`.
    ///
    /// No direct Fortran counterpart; stands in for the workspace arrays filled by `shaeci`/`zfinit`.
    #[inline]
    fn tables<T: TypedTables>(&self) -> Result<&ParityHarmonicTables<T>, String> {
        T::get_tables(self)
    }

    /// Typed access to the real-FFT plan cache for `T`.
    ///
    /// No direct Fortran counterpart; stands in for `hrffti`/`whrfft` workspace initialization.
    #[inline]
    pub(crate) fn fft<T: TypedTables>(&self) -> &FftCache<T> {
        T::get_fft(self)
    }

    /// Scalar spherical harmonic analysis of `nt` grid fields into triangular complex spectra.
    ///
    /// For each field `g(theta_i, phi_j)` the output holds the complex coefficient
    /// `spec(m,n) = 0.5 * (a(m+1,n+1) + i*b(m+1,n+1))`, where `a`, `b` are the SPHEREPACK
    /// coefficients of `shaec` for `isym = 0`. With `phi_j = j*2*pi/nlon`, `theta_i` the
    /// colatitude of row `i` (uniform `pi*(i-1)/(nlat-1)` for regular grids, Gaussian points for
    /// Gaussian grids) and `pbar` the normalized associated Legendre functions, the Fortran
    /// definitions are
    ///
    /// ```text
    /// pbar(m,n,theta) = sqrt((2n+1) (n-m)! / (2 (n+m)!)) sin(theta)^m / (2^n n!)
    ///                   times the (n+m)th derivative of (x^2-1)^n with respect to x = cos(theta)
    /// c(m,i) = 2/nlon * sum over j of g(i,j) cos(m phi_j)
    /// s(m,i) = 2/nlon * sum over j of g(i,j) sin(m phi_j)
    /// a(m+1,n+1) = sum over i of c(m+1,i) zbar(m,n,theta_i)
    /// b(m+1,n+1) = sum over i of s(m+1,i) zbar(m,n,theta_i)
    /// mmax = min(nlat, nlon/2 + 1),  m = 0, ..., mmax-1,  n = m, ..., nlat-1
    /// ```
    ///
    /// where `zbar` is the quadrature function built from `pbar` (for the regular grid as given in the
    /// `shaec` header; for the Gaussian grid the Gaussian quadrature weights from `gaqd` enter
    /// instead, see `shagc`/`shags`). The truncation `ntrunc` limits the output to
    /// `n <= ntrunc` and `m <= ntrunc`.
    ///
    /// # Arguments
    ///
    /// - `grid`: input array of shape `(nt, nlat, nlon)`, C-order; `nt` is the number of analyses
    ///   (`k = 1, ..., nt` in Fortran).
    /// - `out_spec`: output slice of length at least `nt * nmdim`, with
    ///   `nmdim = (ntrunc+1)*(ntrunc+2)/2`; field `k` occupies `out_spec[k*nmdim..(k+1)*nmdim]` in
    ///   the packed `(m, n)` layout (`spectral_offset(m, ntrunc) + (n - m)`).
    /// - `ntrunc`: triangular truncation wavenumber.
    /// - `south_to_north`: `true` if grid row 0 is the southernmost latitude, `false` if row 0 is
    ///   the northernmost (SPHEREPACK order, `theta(1)` nearest the north pole).
    ///
    /// # Edge cases
    ///
    /// Returns immediately when `nt == 0`. `out_spec` is zero-filled first, so coefficients with
    /// `m >= mmax` or beyond the supported degree stay zero (Fortran zeroes `a(mp1,np1,k)` and
    /// `b(mp1,np1,k)` before accumulating). There are no `ierror` codes: the geometry is validated
    /// in `new`, and array shapes are not checked here (a too-short `out_spec` panics).
    ///
    /// Fortran: shaec.f / shaec (also shaes.f / shaes; for Gaussian grids shagc.f / shagc and
    /// shags.f / shags), with `twodtooned.f` for the packing into complex spectra
    ///
    /// Difference from Fortran: only the full-sphere case `isym = 0` is implemented; output is the
    /// packed complex spectrum scaled by 0.5 instead of separate `a`, `b` arrays of shape
    /// `(mdab, ndab, nt)`; the real FFT (`realfft`) replaces `hrfftf`; the per-`m` sums over `i` are
    /// matrix products (`faer`); the batch is tiled and processed in parallel (`rayon`).
    pub fn grdtospec<T: TypedTables>(
        &self,
        grid: &ndarray::ArrayView3<'_, T>,
        out_spec: &mut [Complex<T>],
        ntrunc: usize,
        south_to_north: bool,
    ) -> Result<(), String> {
        // nt is the number of analyses (third index k = 1,...,nt of the Fortran arrays g, a, b).
        let nt = grid.shape()[0];
        let nmdim = crate::spectral::nmdim_from_ntrunc(ntrunc);
        if nt == 0 {
            return Ok(());
        }

        let tables = self.tables::<T>()?;
        if self.is_computed() && self.gridtype == GridType::Regular {
            return self.grdtospec_regular_computed(tables, grid, out_spec, ntrunc, south_to_north);
        }
        let imid = tables.imid;
        let imm1 = tables.imm1;
        // mmax = min0(nlat, nlon/2+1) (shaec1), here also limited to ntrunc+1 zonal wavenumbers.
        let mmax = tables.mmax_scalar.min(ntrunc + 1);
        let nlat = self.nlat;
        let nlon = self.nlon;
        // For even nlon the m = nlon/2 Fourier term is the Nyquist term; Fortran halves it: ge(i,nlon,k) = .5*ge(i,nlon,k) (loop 36), and then uses only the cosine coefficient a (mdo = mmax-1 rule).
        let has_nyquist = nlon % 2 == 0 && (nlon / 2) < mmax;
        // Fortran scales the folded rows by tsn = 2/nlon (fsn = 4/nlon for hemispheric input); using 1/nlon yields the 0.5 * (a + i b) normalization of twodtooned.f.
        // For Gaussian grids, fold the northern-hemisphere quadrature weight directly into the row scale.
        let is_gaussian = self.gridtype == GridType::Gaussian;
        let inv_nlon = T::from_real(1.0 / (nlon as f64));
        let weights_scale = &tables.weights_div_nlon;

        let m_active_len = if mmax == 0 {
            0
        } else {
            spectral_offset(mmax, ntrunc)
        };
        let per_field_bytes =
            scalar_analysis_per_field_bytes(mmax, imid, imm1, m_active_len, T::BYTES);
        let max_tile =
            compute_tile_size_with_budget(per_field_bytes, nt, analysis_scratch_budget_bytes());

        let fft_pair = self.fft::<T>().get_or_plan(nlon);
        let r2c = &fft_pair.r2c;
        let scratch_len = r2c.get_scratch_len();

        let max_cols = 2 * max_tile;
        let max_fe_stride = padded_stride(imid * max_cols);
        let max_fo_stride = padded_stride(imm1 * max_cols);

        // Check out reusable pooled tile buffers (returned automatically via RAII guard).
        let max_rows_even = rows_even_for_m(0, ntrunc).max(1);
        let mut ws = self.scratch.checkout::<T>();
        let (f_even, f_odd, spec_tri, fft_even_ki, fft_odd_ki) = ws.scalar_analysis(
            mmax * max_fe_stride,
            mmax * max_fo_stride,
            m_active_len * max_cols,
            max_tile * imid * mmax,
            max_tile * imm1 * mmax,
        );

        let mut start = 0usize;
        while start < nt {
            let tile = (nt - start).min(max_tile);
            let cols = 2 * tile;
            let fe_m_stride = padded_stride(imid * cols);
            let fo_m_stride = padded_stride(imm1 * cols);
            let par_m = mmax * imid * cols >= PAR_WORK_THRESHOLD;

            // Step 1: Fold N/S + r2c along lon
            fold_fft_scalar_tile(
                r2c.as_ref(),
                scratch_len,
                grid,
                start,
                tile,
                nlat,
                nlon,
                imid,
                imm1,
                0,
                mmax,
                has_nyquist,
                south_to_north,
                is_gaussian,
                inv_nlon,
                weights_scale,
                fft_even_ki,
                fft_odd_ki,
            )?;

            // Step 2: Cache-line-friendly strip pack (strips of 8 m's) into f_even / f_odd
            let pack_strip = |(strip_idx, (fe_strip, fo_strip)): (usize, (&mut [T], &mut [T]))| {
                let m0 = strip_idx * 8;
                let m_cnt = fe_strip.len() / fe_m_stride;
                for i in 0..imid {
                    for tk in 0..tile {
                        let src_base = (tk * imid + i) * mmax + m0;
                        for dm in 0..m_cnt {
                            let c = fft_even_ki[src_base + dm];
                            let dst_idx = dm * fe_m_stride + i * cols + 2 * tk;
                            fe_strip[dst_idx] = c.re;
                            fe_strip[dst_idx + 1] = c.im;
                        }
                    }
                }
                for i in 0..imm1 {
                    for tk in 0..tile {
                        let src_base = (tk * imm1 + i) * mmax + m0;
                        for dm in 0..m_cnt {
                            let c = fft_odd_ki[src_base + dm];
                            let dst_idx = dm * fo_m_stride + i * cols + 2 * tk;
                            fo_strip[dst_idx] = c.re;
                            fo_strip[dst_idx + 1] = c.im;
                        }
                    }
                }
            };
            if par_m {
                par_zip2_chunks_mut(
                    &mut f_even[..mmax * fe_m_stride],
                    8 * fe_m_stride,
                    &mut f_odd[..mmax * fo_m_stride],
                    8 * fo_m_stride,
                    |idx, fe_s, fo_s| pack_strip((idx, (fe_s, fo_s))),
                );
            } else {
                f_even[..mmax * fe_m_stride]
                    .chunks_mut(8 * fe_m_stride)
                    .zip(f_odd[..mmax * fo_m_stride].chunks_mut(8 * fo_m_stride))
                    .enumerate()
                    .for_each(pack_strip);
            }

            // Step 3: Legendre transform into compact triangular spec_tri
            {
                let mut tri_blocks =
                    split_triangular_mut(&mut spec_tri[..m_active_len * cols], mmax, ntrunc, cols);
                if self.is_computed() {
                    self.grdtospec_computed(
                        tables,
                        &f_even,
                        &f_odd,
                        fe_m_stride,
                        fo_m_stride,
                        mmax,
                        ntrunc,
                        cols,
                        par_m,
                        &mut tri_blocks,
                    );
                } else {
                    let sc = tables.ensure_scalar_for(ntrunc);
                    let ze = sc.z_even.as_ref().unwrap_or(&sc.p_even);
                    let zo = sc.z_odd.as_ref().unwrap_or(&sc.p_odd);
                    let run_gemm_m = |tmp: &mut Vec<T>, (m, tri_m): &mut (usize, &mut [T])| {
                        let m = *m;
                        let ne = ze.rows_for_m(m, ntrunc);
                        if ne > 0 && imid > 0 {
                            let z_blk = ze.block_for_m(m, ntrunc);
                            let fe_m = &f_even[m * fe_m_stride..m * fe_m_stride + imid * cols];
                            T::faer_gemm(
                                tmp,
                                ne,
                                cols,
                                Accum::Replace,
                                z_blk,
                                ne,
                                imid,
                                true,
                                fe_m,
                                imid,
                                cols,
                            );
                            for r in 0..ne {
                                tri_m[(2 * r) * cols..(2 * r + 1) * cols]
                                    .copy_from_slice(&tmp[r * cols..(r + 1) * cols]);
                            }
                        }
                        let no = zo.rows_for_m(m, ntrunc);
                        if no > 0 && imm1 > 0 {
                            let z_blk = zo.block_for_m(m, ntrunc);
                            let fo_m = &f_odd[m * fo_m_stride..m * fo_m_stride + imm1 * cols];
                            T::faer_gemm(
                                tmp,
                                no,
                                cols,
                                Accum::Replace,
                                z_blk,
                                no,
                                imm1,
                                true,
                                fo_m,
                                imm1,
                                cols,
                            );
                            for r in 0..no {
                                tri_m[(2 * r + 1) * cols..(2 * r + 2) * cols]
                                    .copy_from_slice(&tmp[r * cols..(r + 1) * cols]);
                            }
                        }
                    };
                    exec_tri_m(
                        par_m,
                        &mut tri_blocks,
                        &|| vec![T::ZERO; max_rows_even * cols],
                        &run_gemm_m,
                    );
                }
            }

            // Step 4: Sequential contiguous scatter per field (parallel across tile)
            let scatter_field = |(tk, out_row): (usize, &mut [Complex<T>])| {
                for nm in 0..m_active_len {
                    let idx = nm * cols + 2 * tk;
                    out_row[nm] = Complex::new(spec_tri[idx], spec_tri[idx + 1]);
                }
                if m_active_len < nmdim {
                    out_row[m_active_len..nmdim].fill(T::complex_zero());
                }
            };
            let out_slice = &mut out_spec[start * nmdim..(start + tile) * nmdim];
            if tile >= 2 && tile * nmdim >= PAR_WORK_THRESHOLD {
                par_chunks_mut(out_slice, nmdim, |tk, row| scatter_field((tk, row)));
            } else {
                out_slice
                    .chunks_mut(nmdim)
                    .enumerate()
                    .for_each(scatter_field);
            }

            start += tile;
        }
        Ok(())
    }

    /// Scalar spherical harmonic synthesis of `nt` triangular complex spectra onto the grid.
    ///
    /// Inverse of `grdtospec`: for each field it evaluates, with `pbar` the normalized associated
    /// Legendre functions and `mmax = min(nlat, nlon/2 + 1)`, the SPHEREPACK synthesis (`shsec`
    /// header, `isym = 0`)
    ///
    /// ```text
    /// g(i,j) = sum over n = 0..nlat-1 of  .5 * pbar(0,n,theta(i)) * a(1,n+1)
    ///        + sum over m = 1..mmax-1 of sum over n = m..nlat-1 of
    ///            pbar(m,n,theta(i)) * ( a(m+1,n+1) cos(m phi(j)) - b(m+1,n+1) sin(m phi(j)) )
    /// ```
    ///
    /// with `a(m+1,n+1) + i*b(m+1,n+1) = 2 * spec(m,n)` (the 0.5 scale of `twodtooned.f`). The sum is
    /// restricted to `n <= ntrunc`.
    ///
    /// # Arguments
    ///
    /// - `spec`: complex spectra, shape `(nt, nmdim)` with `nmdim = (ntrunc+1)*(ntrunc+2)/2`, in the
    ///   packed `(m, n)` layout; `nt = spec.shape()[0]`.
    /// - `ntrunc`: triangular truncation wavenumber.
    /// - `out_grid`: output slice of length at least `nt * nlat * nlon`, C-order `(nt, nlat, nlon)`.
    /// - `south_to_north`: `true` if grid row 0 is the southernmost latitude, `false` if row 0 is the
    ///   northernmost (SPHEREPACK order).
    ///
    /// # Edge cases
    ///
    /// Returns immediately for `nt == 0`. For even `nlon`, the `m = nlon/2` (Nyquist) term uses only
    /// the cosine part (imaginary part dropped, real part doubled), as in `shsec1` where the
    /// `mdo = mmax-1` rule keeps only `a(mmax,np1,k)` and `ge(i,nlon,k)` is multiplied by 2. For
    /// `m = 0` the imaginary part is ignored. There are no `ierror` codes; `out_grid` is fully
    /// overwritten.
    ///
    /// Fortran: shsec.f / shsec (also shses.f / shses; Gaussian grids shsgc.f / shsgc and
    /// shsgs.f / shsgs), with `onedtotwod.f` for the unpacking of the complex spectra
    ///
    /// Difference from Fortran: only `isym = 0` is implemented; input is the packed complex spectrum
    /// instead of `a`, `b` arrays; the inverse real FFT (`realfft` c2r) replaces `hrfftb`; per-`m`
    /// Legendre sums are matrix products (`faer`); batch tiling and `rayon` parallelism are used.
    pub fn spectogrd<T: TypedTables>(
        &self,
        spec: &ndarray::ArrayView2<'_, Complex<T>>,
        ntrunc: usize,
        out_grid: &mut [T],
        south_to_north: bool,
    ) -> Result<(), String> {
        self.spectogrd_batch(spec, None, ntrunc, out_grid, None, south_to_north)
    }

    /// Paired scalar spherical harmonic synthesis of two spectra `(spec_a, spec_b)` in a single pass.
    ///
    /// Shares the Legendre table loads, GEMMs, and parallel passes across both fields. Used by
    /// `getpsichi` to synthesise streamfunction `psi` and velocity potential `chi` together.
    ///
    /// No direct Fortran counterpart.
    pub fn spectogrd_pair<T: TypedTables>(
        &self,
        spec_a: &ndarray::ArrayView2<'_, Complex<T>>,
        spec_b: &ndarray::ArrayView2<'_, Complex<T>>,
        ntrunc: usize,
        out_a: &mut [T],
        out_b: &mut [T],
        south_to_north: bool,
    ) -> Result<(), String> {
        self.spectogrd_batch(
            spec_a,
            Some(spec_b),
            ntrunc,
            out_a,
            Some(out_b),
            south_to_north,
        )
    }

    fn spectogrd_batch<T: TypedTables>(
        &self,
        spec_a: &ndarray::ArrayView2<'_, Complex<T>>,
        spec_b: Option<&ndarray::ArrayView2<'_, Complex<T>>>,
        ntrunc: usize,
        out_a: &mut [T],
        mut out_b: Option<&mut [T]>,
        south_to_north: bool,
    ) -> Result<(), String> {
        let nt = spec_a.shape()[0];
        if nt == 0 {
            return Ok(());
        }
        let tables = self.tables::<T>()?;
        let imid = tables.imid;
        let imm1 = tables.imm1;
        let mmax = tables.mmax_scalar.min(ntrunc + 1);
        let nlat = self.nlat;
        let nlon = self.nlon;
        let nfreq = nlon / 2 + 1;
        let is_odd_nlat = nlat % 2 == 1;
        let has_nyquist = nlon % 2 == 0 && (nlon / 2) < mmax;
        let nfields_per_k = if spec_b.is_some() { 2 } else { 1 };
        let plane = nlat * nlon;

        let per_field_bytes =
            scalar_synthesis_per_field_bytes(mmax, imid, imm1, nfields_per_k, T::BYTES);
        let max_tile =
            compute_tile_size_with_budget(per_field_bytes, nt, synthesis_scratch_budget_bytes());

        let fft_pair = self.fft::<T>().get_or_plan(nlon);
        let c2r = &fft_pair.c2r;
        let scratch_len = c2r.get_scratch_len();
        let nthreads = active_threads();

        let max_cols = 2 * max_tile * nfields_per_k;
        let max_fe_stride = padded_stride(imid * max_cols);
        let max_fo_stride = padded_stride(imm1 * max_cols);
        let mut ws = self.scratch.checkout::<T>();
        let (f_even, f_odd) = ws.real_pair(mmax * max_fe_stride, mmax * max_fo_stride);
        let max_rows = rows_even_for_m(0, ntrunc).max(1);

        let mut start = 0usize;
        while start < nt {
            let tile = (nt - start).min(max_tile);
            let eff_t = tile * nfields_per_k;
            let cols = 2 * eff_t;
            let fe_m_stride = padded_stride(imid * cols);
            let fo_m_stride = padded_stride(imm1 * cols);
            let work_elems = eff_t * plane;
            let par_m = mmax * imid * cols >= PAR_WORK_THRESHOLD;

            // Step 1 & 2 merged: single Rayon pass over m computes BOTH even and odd Legendre synthesis.
            if self.is_computed() {
                self.spectogrd_computed(
                    tables,
                    spec_a,
                    spec_b,
                    start,
                    tile,
                    ntrunc,
                    mmax,
                    cols,
                    fe_m_stride,
                    fo_m_stride,
                    has_nyquist,
                    par_m,
                    f_even,
                    f_odd,
                );
            } else {
                let sc = tables.ensure_scalar_for(ntrunc);
                let do_syn_m =
                    |spec_m: &mut Vec<T>, (m, (fe_m, fo_m)): (usize, (&mut [T], &mut [T]))| {
                        let m_base = spectral_offset(m, ntrunc);
                        let nyq_scale = if has_nyquist && m == nlon / 2 {
                            T::TWO
                        } else {
                            T::ONE
                        };
                        let zero_im = m == 0 || (has_nyquist && m == nlon / 2);

                        let ne = sc.p_even.rows_for_m(m, ntrunc);
                        if ne == 0 || imid == 0 {
                            fe_m[..imid * cols].fill(T::ZERO);
                        } else {
                            for r in 0..ne {
                                let nm = m_base + 2 * r;
                                let dst_row = &mut spec_m[r * cols..(r + 1) * cols];
                                for tk in 0..tile {
                                    let ca = spec_a[[start + tk, nm]];
                                    dst_row[2 * tk] = ca.re * nyq_scale;
                                    dst_row[2 * tk + 1] = if zero_im { T::ZERO } else { ca.im };
                                    if let Some(sb) = spec_b {
                                        let cb = sb[[start + tk, nm]];
                                        let idx = tile + tk;
                                        dst_row[2 * idx] = cb.re * nyq_scale;
                                        dst_row[2 * idx + 1] =
                                            if zero_im { T::ZERO } else { cb.im };
                                    }
                                }
                            }
                            let p_blk = sc.p_even.block_for_m(m, ntrunc);
                            T::faer_gemm(
                                fe_m,
                                imid,
                                cols,
                                Accum::Replace,
                                p_blk,
                                imid,
                                ne,
                                false,
                                spec_m,
                                ne,
                                cols,
                            );
                        }

                        let no = sc.p_odd.rows_for_m(m, ntrunc);
                        if no == 0 || imm1 == 0 {
                            fo_m[..imm1 * cols].fill(T::ZERO);
                        } else {
                            for r in 0..no {
                                let nm = m_base + 1 + 2 * r;
                                let dst_row = &mut spec_m[r * cols..(r + 1) * cols];
                                for tk in 0..tile {
                                    let ca = spec_a[[start + tk, nm]];
                                    dst_row[2 * tk] = ca.re * nyq_scale;
                                    dst_row[2 * tk + 1] = if zero_im { T::ZERO } else { ca.im };
                                    if let Some(sb) = spec_b {
                                        let cb = sb[[start + tk, nm]];
                                        let idx = tile + tk;
                                        dst_row[2 * idx] = cb.re * nyq_scale;
                                        dst_row[2 * idx + 1] =
                                            if zero_im { T::ZERO } else { cb.im };
                                    }
                                }
                            }
                            let p_blk = sc.p_odd.block_for_m(m, ntrunc);
                            T::faer_gemm(
                                fo_m,
                                imm1,
                                cols,
                                Accum::Replace,
                                p_blk,
                                imm1,
                                no,
                                false,
                                spec_m,
                                no,
                                cols,
                            );
                        }
                    };
                exec_eo_m(
                    par_m,
                    f_even,
                    f_odd,
                    fe_m_stride,
                    fo_m_stride,
                    mmax,
                    &|| vec![T::ZERO; max_rows * cols],
                    &do_syn_m,
                );
            }

            // Step 3: c2r + unfold
            let init_syn_scratch = || {
                (
                    vec![T::complex_zero(); nfreq],
                    vec![T::complex_zero(); nfreq],
                    vec![T::ZERO; nlon],
                    vec![T::ZERO; nlon],
                    vec![T::complex_zero(); scratch_len],
                )
            };

            let unfold_pair_rows = |ek: usize,
                                    i: usize,
                                    cpx_e: &mut [Complex<T>],
                                    cpx_o: &mut [Complex<T>],
                                    real_e: &mut [T],
                                    real_o: &mut [T],
                                    scratch: &mut [Complex<T>],
                                    row_first: &mut [T],
                                    row_second: &mut [T]|
             -> Result<(), String> {
                for m in 0..mmax {
                    let fe_idx = m * fe_m_stride + i * cols + 2 * ek;
                    let fo_idx = m * fo_m_stride + i * cols + 2 * ek;
                    cpx_e[m] = Complex::new(f_even[fe_idx], f_even[fe_idx + 1]);
                    cpx_o[m] = Complex::new(f_odd[fo_idx], f_odd[fo_idx + 1]);
                }
                if mmax < nfreq {
                    cpx_e[mmax..nfreq].fill(T::complex_zero());
                    cpx_o[mmax..nfreq].fill(T::complex_zero());
                }
                cpx_e[0].im = T::ZERO;
                cpx_o[0].im = T::ZERO;
                if nlon % 2 == 0 {
                    cpx_e[nlon / 2].im = T::ZERO;
                    cpx_o[nlon / 2].im = T::ZERO;
                }
                run_c2r(c2r.as_ref(), cpx_e, real_e, scratch, "realfft c2r failed")?;
                run_c2r(c2r.as_ref(), cpx_o, real_o, scratch, "realfft c2r failed")?;

                if !south_to_north {
                    for j in 0..nlon {
                        let ge_v = real_e[j];
                        let go_v = real_o[j];
                        row_first[j] = ge_v + go_v;
                        row_second[j] = ge_v - go_v;
                    }
                } else {
                    for j in 0..nlon {
                        let ge_v = real_e[j];
                        let go_v = real_o[j];
                        row_second[j] = ge_v + go_v;
                        row_first[j] = ge_v - go_v;
                    }
                }
                Ok(())
            };

            let unfold_eq_row = |ek: usize,
                                 cpx_e: &mut [Complex<T>],
                                 real_e: &mut [T],
                                 scratch: &mut [Complex<T>],
                                 eq_row: &mut [T]|
             -> Result<(), String> {
                let i = imid - 1;
                for m in 0..mmax {
                    let fe_idx = m * fe_m_stride + i * cols + 2 * ek;
                    cpx_e[m] = Complex::new(f_even[fe_idx], f_even[fe_idx + 1]);
                }
                if mmax < nfreq {
                    cpx_e[mmax..nfreq].fill(T::complex_zero());
                }
                cpx_e[0].im = T::ZERO;
                if nlon % 2 == 0 {
                    cpx_e[nlon / 2].im = T::ZERO;
                }
                run_c2r(c2r.as_ref(), cpx_e, real_e, scratch, "realfft c2r failed")?;
                eq_row.copy_from_slice(real_e);
                Ok(())
            };

            let run_field_seq = |ek: usize,
                                 st: &mut (
                Vec<Complex<T>>,
                Vec<Complex<T>>,
                Vec<T>,
                Vec<T>,
                Vec<Complex<T>>,
            ),
                                 field_out: &mut [T]|
             -> Result<(), String> {
                let (cpx_e, cpx_o, real_e, real_o, scratch) = st;
                let (first_half, rest) = field_out.split_at_mut(imm1 * nlon);
                let eq_off = if is_odd_nlat { nlon } else { 0 };
                let (eq_slice, second_half) = rest.split_at_mut(eq_off);
                for (i, (r1, r2)) in first_half
                    .chunks_mut(nlon)
                    .zip(second_half.chunks_mut(nlon).rev())
                    .enumerate()
                {
                    unfold_pair_rows(ek, i, cpx_e, cpx_o, real_e, real_o, scratch, r1, r2)?;
                }
                if is_odd_nlat {
                    unfold_eq_row(ek, cpx_e, real_e, scratch, eq_slice)?;
                }
                Ok(())
            };

            let out_a_tile = &mut out_a[start * plane..(start + tile) * plane];
            let out_b_tile = out_b
                .as_deref_mut()
                .map(|b| &mut b[start * plane..(start + tile) * plane]);

            if work_elems >= PAR_WORK_THRESHOLD {
                if eff_t >= nthreads || eff_t >= 8 {
                    if let Some(ob_tile) = out_b_tile {
                        let mut fields: Vec<&mut [T]> = out_a_tile
                            .chunks_mut(plane)
                            .chain(ob_tile.chunks_mut(plane))
                            .collect();
                        try_par_slice_mut_init(
                            &mut fields,
                            1,
                            init_syn_scratch,
                            |st, ek, field_out| run_field_seq(ek, st, field_out),
                        )?;
                    } else {
                        try_par_chunks_mut_init(
                            out_a_tile,
                            plane,
                            init_syn_scratch,
                            |st, ek, field_out| run_field_seq(ek, st, field_out),
                        )?;
                    }
                } else {
                    let run_one_par_rows = |ek: usize, field_out: &mut [T]| -> Result<(), String> {
                        let (first_half, rest) = field_out.split_at_mut(imm1 * nlon);
                        let eq_off = if is_odd_nlat { nlon } else { 0 };
                        let (eq_slice, second_half) = rest.split_at_mut(eq_off);
                        let mut row_pairs: Vec<(&mut [T], &mut [T])> = first_half
                            .chunks_mut(nlon)
                            .zip(second_half.chunks_mut(nlon).rev())
                            .collect();
                        try_par_slice_mut_init(
                            &mut row_pairs,
                            1,
                            init_syn_scratch,
                            |st, i, (r1, r2)| {
                                let (cpx_e, cpx_o, real_e, real_o, scratch) = st;
                                unfold_pair_rows(
                                    ek, i, cpx_e, cpx_o, real_e, real_o, scratch, r1, r2,
                                )
                            },
                        )?;
                        if is_odd_nlat {
                            let (mut cpx_e, _, mut real_e, _, mut scratch) = init_syn_scratch();
                            unfold_eq_row(ek, &mut cpx_e, &mut real_e, &mut scratch, eq_slice)?;
                        }
                        Ok(())
                    };
                    for (tk, field_out) in out_a_tile.chunks_mut(plane).enumerate() {
                        run_one_par_rows(tk, field_out)?;
                    }
                    if let Some(ob_tile) = out_b_tile {
                        for (tk, field_out) in ob_tile.chunks_mut(plane).enumerate() {
                            run_one_par_rows(tile + tk, field_out)?;
                        }
                    }
                }
            } else {
                let mut st = init_syn_scratch();
                for (tk, field_out) in out_a_tile.chunks_mut(plane).enumerate() {
                    run_field_seq(tk, &mut st, field_out)?;
                }
                if let Some(ob_tile) = out_b_tile {
                    for (tk, field_out) in ob_tile.chunks_mut(plane).enumerate() {
                        run_field_seq(tile + tk, &mut st, field_out)?;
                    }
                }
            }

            start += tile;
        }
        Ok(())
    }

    /// Vector spherical harmonic analysis of `(u, v)` into vorticity and/or divergence spectra.
    ///
    /// For `nt` vector fields given by the eastward component `u` and northward component `v`, it
    /// computes the complex spectra of relative vorticity and divergence (the spharm
    /// `getvrtdivspec`). Internally the SPHEREPACK vector field `(v_sp, w)` is used, where `v_sp` is
    /// the colatitudinal component (positive southward, measured from the north pole) and `w` the
    /// east longitudinal component, so `v_sp = -v` and `w = u`. The Fortran analysis `vhaec`
    /// produces `br, bi, cr, ci` such that, with `b(m,n) = br(m+1,n+1) + i*bi(m+1,n+1)` and
    /// `c(m,n) = cr(m+1,n+1) + i*ci(m+1,n+1)`,
    ///
    /// ```text
    /// h(i,j) = (v_sp, w) = sum over n = 1..nlat-1 of Re[ .5*(b(0,n) bbar(0,n,theta_i) + c(0,n) cbar(0,n,theta_i)) ]
    ///        + sum over m = 1..mmax-1, n = m..nlat-1 of Re[ (b(m,n) bbar(m,n,theta_i) + c(m,n) cbar(m,n,theta_i)) exp(i m phi_j) ]
    /// bbar = (vbar, i*wbar),  cbar = (i*wbar, -vbar)
    /// vbar(m,n,theta) = d pbar(m,n,theta)/d theta / sqrt(n(n+1))
    /// wbar(m,n,theta) = m/sin(theta) * pbar(m,n,theta) / sqrt(n(n+1))
    /// mmax = min(nlat, (nlon+1)/2)  (SPHEREPACK vector wavenumber limit)
    /// ```
    ///
    /// and `twodtooned_vrtdiv.f` converts them to the output spectra (Fortran 1-based `n`, here
    /// 0-based degree `n`, factors `sqrt(n(n+1))`):
    ///
    /// ```text
    /// divspec(m,n) = -(sqrt(n(n+1)) / rsphere) * 0.5 * (br + i*bi)
    /// vrtspec(m,n) =  (sqrt(n(n+1)) / rsphere) * 0.5 * (cr + i*ci)
    /// ```
    ///
    /// # Arguments
    ///
    /// - `ugrid`, `vgrid`: eastward and northward components, shape `(nt, nlat, nlon)`, C-order.
    /// - `out_vrt`: optional output of length at least `nt * nmdim` for the vorticity spectra
    ///   (`nmdim = (ntrunc+1)*(ntrunc+2)/2`, packed `(m, n)` layout); used by `VrtDiv` and `VrtOnly`.
    /// - `out_div`: optional output for the divergence spectra, same layout; used by `VrtDiv` and
    ///   `DivOnly`.
    /// - `ntrunc`: triangular truncation wavenumber.
    /// - `south_to_north`: `true` if grid row 0 is the southernmost latitude, `false` if row 0 is the
    ///   northernmost.
    /// - `mode`: `VectorMode`, equivalent to `ityp = 0` (`VrtDiv`), `1` (`DivOnly`), `2` (`VrtOnly`).
    ///
    /// # Edge cases
    ///
    /// Returns immediately for `nt == 0`. Provided outputs are zero-filled first. Coefficients for
    /// `n = 0` and for `n = nlat-1` with even `m` are always zero (in Fortran,
    /// `br(m+1,nlat), bi, cr, ci` are assumed zero for even `m`, the `ndo1`/`ndo2` rule). Zonal
    /// wavenumbers `m >= mmax` stay zero. No `ierror` codes (Fortran `ierror` 1 to 10).
    ///
    /// Fortran: vhaec.f / vhaec (also vhaes.f / vhaes; Gaussian grids vhagc.f / vhagc and
    /// vhags.f / vhags), with `twodtooned_vrtdiv.f` / `twodtooned_vrtdiv`
    ///
    /// Difference from Fortran: only the full-sphere case (`ityp = 0, 1, 2`) is implemented; `br, bi,
    /// cr, ci` arrays of shape `(mdab, ndab, nt)` are replaced by packed complex vorticity/divergence
    /// spectra (with the 0.5 scale and `rsphere` factor applied directly); input components use the
    /// geographic sign convention (`v_sp = -v`); real FFTs, `faer` matrix products, batch tiling and
    /// `rayon` parallelism replace `hrfftf` and the explicit loops.
    pub fn getvrtdivspec<T: TypedTables>(
        &self,
        ugrid: &ndarray::ArrayView3<'_, T>,
        vgrid: &ndarray::ArrayView3<'_, T>,
        mut out_vrt: Option<&mut [Complex<T>]>,
        mut out_div: Option<&mut [Complex<T>]>,
        ntrunc: usize,
        south_to_north: bool,
        mode: VectorMode,
    ) -> Result<(), String> {
        let nt = ugrid.shape()[0];
        let nmdim = crate::spectral::nmdim_from_ntrunc(ntrunc);
        if nt == 0 {
            return Ok(());
        }
        // Zero any unused output slice passed by a direct Rust caller in single-component mode.
        if mode == VectorMode::VrtOnly {
            if let Some(ref mut d) = out_div {
                d[..nt * nmdim].fill(T::complex_zero());
            }
        } else if mode == VectorMode::DivOnly {
            if let Some(ref mut v) = out_vrt {
                v[..nt * nmdim].fill(T::complex_zero());
            }
        }

        let tables = self.tables::<T>()?;
        if self.is_computed() && self.gridtype == GridType::Regular {
            return self.getvrtdivspec_regular_computed(
                tables,
                ugrid,
                vgrid,
                out_vrt,
                out_div,
                ntrunc,
                south_to_north,
                mode,
            );
        }
        let imid = tables.imid;
        let imm1 = tables.imm1;
        // mmax = min0(nlat, (nlon+1)/2) for vectors (vhaec1), here also limited to ntrunc+1.
        let mmax = tables.mmax_vector.min(ntrunc + 1);
        let nlat = self.nlat;
        let nlon = self.nlon;
        // The 0.5 scale of twodtooned_vrtdiv.f (scale = 0.5) is absorbed by folding with 1/nlon instead of the Fortran tsn = 2/nlon.
        // For Gaussian grids, fold the northern-hemisphere quadrature weight directly into the row scale.
        let is_gaussian = self.gridtype == GridType::Gaussian;
        let inv_nlon = T::from_real(1.0 / (nlon as f64));
        let weights_scale = &tables.weights_div_nlon;
        let inv_r = 1.0 / self.rsphere;

        // Precompute sqrt(n*(n+1))/rsphere scaling factors
        // Conversion factor sqrt(n*(n+1))/rsphere of twodtooned_vrtdiv.f (written there with the 1-based degree as sqrt(n*(n-1))).
        let mut n_factors = vec![T::ZERO; ntrunc + 1];
        for n in 1..=ntrunc {
            let nf = n as f64;
            n_factors[n] = T::from_real((nf * (nf + 1.0)).sqrt() * inv_r);
        }

        // Number of GEMM RHS columns per block:
        // VrtDiv -> 4*tile (B_re, B_im, C_re, C_im)
        // DivOnly -> 2*tile (B_re, B_im)
        // VrtOnly -> 2*tile (C_re, C_im)
        let col_mult = match mode {
            VectorMode::VrtDiv => 4,
            VectorMode::DivOnly | VectorMode::VrtOnly => 2,
        };
        let m_active_len = if mmax == 0 {
            0
        } else {
            spectral_offset(mmax, ntrunc)
        };
        let per_field_bytes =
            vector_analysis_per_field_bytes(mmax, imid, imm1, m_active_len, col_mult, T::BYTES);
        let max_tile =
            compute_tile_size_with_budget(per_field_bytes, nt, analysis_scratch_budget_bytes());

        let fft_pair = self.fft::<T>().get_or_plan(nlon);
        let r2c = &fft_pair.r2c;
        let scratch_len = r2c.get_scratch_len();

        let max_cols = col_mult * max_tile;
        let max_imm1_stride = padded_stride(imm1 * max_cols);
        let max_imid_stride = padded_stride(imid * max_cols);

        let max_rows = rows_even_for_m(0, ntrunc)
            .max(rows_odd_for_m(0, ntrunc))
            .max(1);

        // Check out reusable pooled tile buffers (returned automatically via RAII guard).
        let mut ws = self.scratch.checkout::<T>();
        let (
            rhs_zv_even,
            rhs_zw_even,
            rhs_zv_odd,
            rhs_zw_odd,
            spec_tri,
            ve_ki,
            vo_ki,
            we_ki,
            wo_ki,
        ) = ws.vector_analysis(
            mmax * max_imm1_stride,
            mmax * max_imid_stride,
            mmax * max_imid_stride,
            mmax * max_imm1_stride,
            m_active_len * max_cols,
            max_tile * imid * mmax,
            max_tile * imm1 * mmax,
            max_tile * imid * mmax,
            max_tile * imm1 * mmax,
        );

        let mut start = 0usize;
        while start < nt {
            let tile = (nt - start).min(max_tile);
            let cols = col_mult * tile;
            let imm1_stride = padded_stride(imm1 * cols);
            let imid_stride = padded_stride(imid * cols);
            let par_m = mmax * imid * cols >= PAR_WORK_THRESHOLD;

            // Step 1: fold (v = -v_geo, w = +u_geo) and run r2c
            fold_fft_vector_tile(
                r2c.as_ref(),
                scratch_len,
                ugrid,
                vgrid,
                start,
                tile,
                nlat,
                nlon,
                imid,
                imm1,
                0,
                mmax,
                south_to_north,
                is_gaussian,
                inv_nlon,
                weights_scale,
                ve_ki,
                vo_ki,
                we_ki,
                wo_ki,
            )?;

            // Step 2: Pack RHS matrices per 8-wavenumber strip (cache-line-friendly reads from *_ki)
            let pack_vec_strip = |(strip_idx, (((zve_s, zwe_s), zvo_s), zwo_s)): (
                usize,
                (((&mut [T], &mut [T]), &mut [T]), &mut [T]),
            )| {
                let m0 = strip_idx * 8;
                let m_cnt = zve_s.len() / imm1_stride;
                for i in 0..imm1 {
                    for tk in 0..tile {
                        let base = (tk * imm1 + i) * mmax + m0;
                        for dm in 0..m_cnt {
                            let vo = vo_ki[base + dm];
                            let wo = wo_ki[base + dm];
                            let off_e = dm * imm1_stride + i * cols;
                            let off_o = dm * imm1_stride + i * cols;
                            match mode {
                                VectorMode::VrtDiv => {
                                    zve_s[off_e + 4 * tk] = vo.re;
                                    zve_s[off_e + 4 * tk + 1] = vo.im;
                                    zve_s[off_e + 4 * tk + 2] = -wo.re;
                                    zve_s[off_e + 4 * tk + 3] = -wo.im;
                                    zwo_s[off_o + 4 * tk] = wo.im;
                                    zwo_s[off_o + 4 * tk + 1] = -wo.re;
                                    zwo_s[off_o + 4 * tk + 2] = vo.im;
                                    zwo_s[off_o + 4 * tk + 3] = -vo.re;
                                }
                                VectorMode::DivOnly => {
                                    zve_s[off_e + 2 * tk] = vo.re;
                                    zve_s[off_e + 2 * tk + 1] = vo.im;
                                    zwo_s[off_o + 2 * tk] = wo.im;
                                    zwo_s[off_o + 2 * tk + 1] = -wo.re;
                                }
                                VectorMode::VrtOnly => {
                                    zve_s[off_e + 2 * tk] = -wo.re;
                                    zve_s[off_e + 2 * tk + 1] = -wo.im;
                                    zwo_s[off_o + 2 * tk] = vo.im;
                                    zwo_s[off_o + 2 * tk + 1] = -vo.re;
                                }
                            }
                        }
                    }
                }
                for i in 0..imid {
                    for tk in 0..tile {
                        let base = (tk * imid + i) * mmax + m0;
                        for dm in 0..m_cnt {
                            let ve = ve_ki[base + dm];
                            let we = we_ki[base + dm];
                            let off_e = dm * imid_stride + i * cols;
                            let off_o = dm * imid_stride + i * cols;
                            match mode {
                                VectorMode::VrtDiv => {
                                    zwe_s[off_e + 4 * tk] = we.im;
                                    zwe_s[off_e + 4 * tk + 1] = -we.re;
                                    zwe_s[off_e + 4 * tk + 2] = ve.im;
                                    zwe_s[off_e + 4 * tk + 3] = -ve.re;
                                    zvo_s[off_o + 4 * tk] = ve.re;
                                    zvo_s[off_o + 4 * tk + 1] = ve.im;
                                    zvo_s[off_o + 4 * tk + 2] = -we.re;
                                    zvo_s[off_o + 4 * tk + 3] = -we.im;
                                }
                                VectorMode::DivOnly => {
                                    zwe_s[off_e + 2 * tk] = we.im;
                                    zwe_s[off_e + 2 * tk + 1] = -we.re;
                                    zvo_s[off_o + 2 * tk] = ve.re;
                                    zvo_s[off_o + 2 * tk + 1] = ve.im;
                                }
                                VectorMode::VrtOnly => {
                                    zwe_s[off_e + 2 * tk] = ve.im;
                                    zwe_s[off_e + 2 * tk + 1] = -ve.re;
                                    zvo_s[off_o + 2 * tk] = -we.re;
                                    zvo_s[off_o + 2 * tk + 1] = -we.im;
                                }
                            }
                        }
                    }
                }
            };
            if par_m {
                par_zip4_chunks_mut(
                    &mut rhs_zv_even[..mmax * imm1_stride],
                    8 * imm1_stride,
                    &mut rhs_zw_even[..mmax * imid_stride],
                    8 * imid_stride,
                    &mut rhs_zv_odd[..mmax * imid_stride],
                    8 * imid_stride,
                    &mut rhs_zw_odd[..mmax * imm1_stride],
                    8 * imm1_stride,
                    |idx, a, b, c, d| pack_vec_strip((idx, (((a, b), c), d))),
                );
            } else {
                rhs_zv_even[..mmax * imm1_stride]
                    .chunks_mut(8 * imm1_stride)
                    .zip(rhs_zw_even[..mmax * imid_stride].chunks_mut(8 * imid_stride))
                    .zip(rhs_zv_odd[..mmax * imid_stride].chunks_mut(8 * imid_stride))
                    .zip(rhs_zw_odd[..mmax * imm1_stride].chunks_mut(8 * imm1_stride))
                    .enumerate()
                    .for_each(pack_vec_strip);
            }

            // Step 3: Even + odd vector Legendre transform + sqrt(n(n+1))/R scaling into spec_tri
            {
                let mut tri_blocks =
                    split_triangular_mut(&mut spec_tri[..m_active_len * cols], mmax, ntrunc, cols);
                if !self.is_computed() {
                    let vt = tables.ensure_vector_for(ntrunc);
                    let zve = vt.zv_even.as_ref().unwrap_or(&vt.v_even);
                    let zvo = vt.zv_odd.as_ref().unwrap_or(&vt.v_odd);
                    let zwe = vt.zw_even.as_ref().unwrap_or(&vt.w_even);
                    let zwo = vt.zw_odd.as_ref().unwrap_or(&vt.w_odd);
                    let run_vec_m = |tmp: &mut Vec<T>, (m, tri_m): &mut (usize, &mut [T])| {
                        let m = *m;

                        let ne = zve.rows_for_m(m, ntrunc);
                        if ne > 0 {
                            let zv_blk = zve.block_for_m(m, ntrunc);
                            let zve_m =
                                &rhs_zv_even[m * imm1_stride..m * imm1_stride + imm1 * cols];
                            T::faer_gemm(
                                tmp,
                                ne,
                                cols,
                                Accum::Replace,
                                zv_blk,
                                ne,
                                imm1,
                                true,
                                zve_m,
                                imm1,
                                cols,
                            );
                            if m > 0 && imid > 0 {
                                let zw_blk = zwe.block_for_m(m, ntrunc);
                                let zwe_m =
                                    &rhs_zw_even[m * imid_stride..m * imid_stride + imid * cols];
                                T::faer_gemm(
                                    tmp,
                                    ne,
                                    cols,
                                    Accum::Add,
                                    zw_blk,
                                    ne,
                                    imid,
                                    true,
                                    zwe_m,
                                    imid,
                                    cols,
                                );
                            }
                            for r in 0..ne {
                                let n = m + 2 * r;
                                let dst_row = &mut tri_m[(2 * r) * cols..(2 * r + 1) * cols];
                                if n == 0 || (n == nlat - 1 && m % 2 == 0) {
                                    dst_row.fill(T::ZERO);
                                    continue;
                                }
                                scale_vec_spec_row(
                                    dst_row,
                                    &tmp[r * cols..(r + 1) * cols],
                                    n_factors[n],
                                    mode,
                                    tile,
                                );
                            }
                        }

                        let no = zvo.rows_for_m(m, ntrunc);
                        if no > 0 {
                            let zv_blk = zvo.block_for_m(m, ntrunc);
                            let zvo_m = &rhs_zv_odd[m * imid_stride..m * imid_stride + imid * cols];
                            T::faer_gemm(
                                tmp,
                                no,
                                cols,
                                Accum::Replace,
                                zv_blk,
                                no,
                                imid,
                                true,
                                zvo_m,
                                imid,
                                cols,
                            );
                            if m > 0 && imm1 > 0 {
                                let zw_blk = zwo.block_for_m(m, ntrunc);
                                let zwo_m =
                                    &rhs_zw_odd[m * imm1_stride..m * imm1_stride + imm1 * cols];
                                T::faer_gemm(
                                    tmp,
                                    no,
                                    cols,
                                    Accum::Add,
                                    zw_blk,
                                    no,
                                    imm1,
                                    true,
                                    zwo_m,
                                    imm1,
                                    cols,
                                );
                            }
                            for r in 0..no {
                                let n = m + 1 + 2 * r;
                                let dst_row = &mut tri_m[(2 * r + 1) * cols..(2 * r + 2) * cols];
                                if n == nlat - 1 && m % 2 == 0 {
                                    dst_row.fill(T::ZERO);
                                    continue;
                                }
                                scale_vec_spec_row(
                                    dst_row,
                                    &tmp[r * cols..(r + 1) * cols],
                                    n_factors[n],
                                    mode,
                                    tile,
                                );
                            }
                        }
                    };

                    exec_tri_m(
                        par_m,
                        &mut tri_blocks,
                        &|| vec![T::ZERO; max_rows * cols],
                        &run_vec_m,
                    );
                } else {
                    self.getvrtdivspec_computed(
                        tables,
                        &rhs_zv_even,
                        &rhs_zw_even,
                        &rhs_zv_odd,
                        &rhs_zw_odd,
                        imm1_stride,
                        imid_stride,
                        mmax,
                        ntrunc,
                        tile,
                        cols,
                        mode,
                        &n_factors,
                        par_m,
                        &mut tri_blocks,
                    );
                }
            }

            // Step 4: Sequential contiguous scatter per field (parallel across tile)
            let par_scatter = tile >= 2 && tile * nmdim >= PAR_WORK_THRESHOLD;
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
                            for nm in 0..m_active_len {
                                let idx = nm * cols + 4 * tk;
                                d_row[nm] = Complex::new(spec_tri[idx], spec_tri[idx + 1]);
                                v_row[nm] = Complex::new(spec_tri[idx + 2], spec_tri[idx + 3]);
                            }
                            if m_active_len < nmdim {
                                d_row[m_active_len..nmdim].fill(T::complex_zero());
                                v_row[m_active_len..nmdim].fill(T::complex_zero());
                            }
                        };
                        if par_scatter {
                            par_zip2_chunks_mut(
                                v_tile,
                                nmdim,
                                d_tile,
                                nmdim,
                                |tk, v_row, d_row| {
                                    scatter_both((tk, (v_row, d_row)));
                                },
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
                VectorMode::DivOnly => {
                    if let Some(div_all) = out_div.as_deref_mut() {
                        let d_tile = &mut div_all[start * nmdim..(start + tile) * nmdim];
                        let scatter_one = |(tk, d_row): (usize, &mut [Complex<T>])| {
                            for nm in 0..m_active_len {
                                let idx = nm * cols + 2 * tk;
                                d_row[nm] = Complex::new(spec_tri[idx], spec_tri[idx + 1]);
                            }
                            if m_active_len < nmdim {
                                d_row[m_active_len..nmdim].fill(T::complex_zero());
                            }
                        };
                        if par_scatter {
                            par_chunks_mut(d_tile, nmdim, |tk, row| scatter_one((tk, row)));
                        } else {
                            d_tile.chunks_mut(nmdim).enumerate().for_each(scatter_one);
                        }
                    }
                }
                VectorMode::VrtOnly => {
                    if let Some(vrt_all) = out_vrt.as_deref_mut() {
                        let v_tile = &mut vrt_all[start * nmdim..(start + tile) * nmdim];
                        let scatter_one = |(tk, v_row): (usize, &mut [Complex<T>])| {
                            for nm in 0..m_active_len {
                                let idx = nm * cols + 2 * tk;
                                v_row[nm] = Complex::new(spec_tri[idx], spec_tri[idx + 1]);
                            }
                            if m_active_len < nmdim {
                                v_row[m_active_len..nmdim].fill(T::complex_zero());
                            }
                        };
                        if par_scatter {
                            par_chunks_mut(v_tile, nmdim, |tk, row| scatter_one((tk, row)));
                        } else {
                            v_tile.chunks_mut(nmdim).enumerate().for_each(scatter_one);
                        }
                    }
                }
            }

            start += tile;
        }
        Ok(())
    }

    /// Vector spherical harmonic synthesis of vorticity/divergence spectra into `(u, v)` grids.
    ///
    /// Inverse of `getvrtdivspec`. The spectra are first converted to the `br, bi, cr, ci`
    /// coefficients (`onedtotwod_vrtdiv.f`, 1-based `n` there, `scale = 0.5`)
    ///
    /// ```text
    /// br + i*bi = -(rsphere / sqrt(n(n+1))) * divspec / 0.5
    /// cr + i*ci =  (rsphere / sqrt(n(n+1))) * vrtspec / 0.5
    /// ```
    ///
    /// (this implementation does not apply the division by `scale = 0.5` explicitly; it is implicit in
    /// the inverse real FFT, which doubles the `m > 0` terms) and then synthesized with the `vhsec`
    /// expansion, using `vbar`, `wbar` as defined in the documentation of `getvrtdivspec`:
    ///
    /// ```text
    /// v_sp(i,j) = sum over n = 1..nlat-1 of .5*br(1,n+1) vbar(0,n,theta_i)
    ///           + sum over m = 1..mmax-1, n = m..nlat-1 of
    ///               (br vbar - ci wbar) cos(m phi_j) - (bi vbar + cr wbar) sin(m phi_j)
    /// w(i,j)    = sum over n = 1..nlat-1 of -.5*cr(1,n+1) vbar(0,n,theta_i)
    ///           + sum over m = 1..mmax-1, n = m..nlat-1 of
    ///               -(cr vbar + bi wbar) cos(m phi_j) + (ci vbar - br wbar) sin(m phi_j)
    /// ```
    ///
    /// where `v_sp` is the colatitudinal (southward) and `w` the east longitudinal component. The
    /// returned components are the geographic ones, `u = w` (eastward) and `v = -v_sp` (northward).
    ///
    /// # Arguments
    ///
    /// - `vrtspec`: optional vorticity spectra, shape `(nt, nmdim)`, packed `(m, n)` layout
    ///   (`nmdim = (ntrunc+1)*(ntrunc+2)/2`); used when `!is_grad`.
    /// - `divspec`: optional divergence spectra, same shape. When `is_grad` is true it is used as the
    ///   scalar spectrum whose gradient is synthesized (see below).
    /// - `nt`: number of fields (`k = 1, ..., nt`).
    /// - `ntrunc`: triangular truncation wavenumber.
    /// - `out_u`, `out_v`: output slices of length at least `nt * nlat * nlon`, C-order
    ///   `(nt, nlat, nlon)`; eastward and northward components.
    /// - `south_to_north`: `true` if grid row 0 is the southernmost latitude, `false` if row 0 is the
    ///   northernmost.
    /// - `is_grad`: if true, only the `B` coefficients are synthesized, with factor
    ///   `+sqrt(n(n+1))/rsphere` applied to the `divspec` array instead of
    ///   `-rsphere/sqrt(n(n+1))`, and the `C` coefficients are zero; this yields the gradient of a
    ///   scalar field (an irrotational vector field). This mode has no direct Fortran counterpart.
    ///
    /// # Edge cases
    ///
    /// Returns immediately for `nt == 0`. A missing spectrum (`None`) contributes zero. Coefficients
    /// with `n = 0`, or `n = nlat-1` with even `m`, are treated as zero (`br, bi, cr, ci(m+1,nlat)` are
    /// assumed zero for even `m`). Zonal wavenumbers `m >= mmax` are not synthesized. For `m = 0`
    /// the imaginary parts of the spectra are ignored. No `ierror` codes.
    ///
    /// Fortran: vhsec.f / vhsec (also vhses.f / vhses; Gaussian grids vhsgc.f / vhsgc and
    /// vhsgs.f / vhsgs), with `onedtotwod_vrtdiv.f` / `onedtotwod_vrtdiv`
    ///
    /// Difference from Fortran: only the full-sphere case (`ityp = 0, 1, 2`) is implemented; spectra
    /// are packed complex arrays rather than `br, bi, cr, ci` of shape `(mdab, ndab, nt)`; real inverse
    /// FFTs, `faer` matrix products, batch tiling and `rayon` parallelism replace `hrfftb` and the
    /// explicit loops; output follows the geographic sign convention.
    pub fn getuv<T: TypedTables>(
        &self,
        vrtspec: Option<&ndarray::ArrayView2<'_, Complex<T>>>,
        divspec: Option<&ndarray::ArrayView2<'_, Complex<T>>>,
        nt: usize,
        ntrunc: usize,
        out_u: &mut [T],
        out_v: &mut [T],
        south_to_north: bool,
        is_grad: bool,
    ) -> Result<(), String> {
        self.getuv_or_grad_batch(
            vrtspec,
            divspec,
            None,
            nt,
            ntrunc,
            out_u,
            out_v,
            None,
            None,
            south_to_north,
            is_grad,
        )
    }

    /// Gradients of two scalar spectral fields (`spec_a`, `spec_b`) synthesised in a single pass.
    ///
    /// Shares the vector Legendre table loads, GEMMs, and parallel passes across both fields.
    /// No direct Fortran counterpart.
    pub fn getgrad_pair<T: TypedTables>(
        &self,
        spec_a: &ndarray::ArrayView2<'_, Complex<T>>,
        spec_b: &ndarray::ArrayView2<'_, Complex<T>>,
        nt: usize,
        ntrunc: usize,
        out_au: &mut [T],
        out_av: &mut [T],
        out_bu: &mut [T],
        out_bv: &mut [T],
        south_to_north: bool,
    ) -> Result<(), String> {
        self.getuv_or_grad_batch(
            None,
            Some(spec_a),
            Some(spec_b),
            nt,
            ntrunc,
            out_au,
            out_av,
            Some(out_bu),
            Some(out_bv),
            south_to_north,
            true,
        )
    }

    fn getuv_or_grad_batch<T: TypedTables>(
        &self,
        vrtspec: Option<&ndarray::ArrayView2<'_, Complex<T>>>,
        divspec: Option<&ndarray::ArrayView2<'_, Complex<T>>>,
        divspec_b: Option<&ndarray::ArrayView2<'_, Complex<T>>>,
        nt: usize,
        ntrunc: usize,
        out_u: &mut [T],
        out_v: &mut [T],
        mut out_bu: Option<&mut [T]>,
        mut out_bv: Option<&mut [T]>,
        south_to_north: bool,
        is_grad: bool,
    ) -> Result<(), String> {
        if nt == 0 {
            return Ok(());
        }
        let has_vrt = vrtspec.is_some() && !is_grad;
        let has_div = divspec.is_some();
        let is_pair = divspec_b.is_some();
        let nfields_per_k = if is_pair { 2 } else { 1 };
        let nlat = self.nlat;
        let nlon = self.nlon;
        let plane = nlat * nlon;
        if !has_div && !has_vrt {
            out_u[..nt * plane].fill(T::ZERO);
            out_v[..nt * plane].fill(T::ZERO);
            if let (Some(bu), Some(bv)) = (out_bu, out_bv) {
                bu[..nt * plane].fill(T::ZERO);
                bv[..nt * plane].fill(T::ZERO);
            }
            return Ok(());
        }

        let tables = self.tables::<T>()?;
        let imid = tables.imid;
        let imm1 = tables.imm1;
        let mmax = tables.mmax_vector.min(ntrunc + 1);
        let nfreq = nlon / 2 + 1;
        let is_odd_nlat = nlat % 2 == 1;

        let mut n_factors = vec![T::ZERO; ntrunc + 1];
        for n in 1..=ntrunc {
            let nf = n as f64;
            let val = if is_grad {
                (nf * (nf + 1.0)).sqrt() / self.rsphere
            } else {
                self.rsphere / (nf * (nf + 1.0)).sqrt()
            };
            n_factors[n] = T::from_real(val);
        }

        let col_mult = 4usize;
        let per_field_bytes = full_vector_synthesis_per_field_bytes(
            mmax,
            imid,
            imm1,
            col_mult,
            nfields_per_k,
            T::BYTES,
        );
        let max_tile =
            compute_tile_size_with_budget(per_field_bytes, nt, synthesis_scratch_budget_bytes());

        let fft_pair = self.fft::<T>().get_or_plan(nlon);
        let c2r = &fft_pair.c2r;
        let scratch_len = c2r.get_scratch_len();
        let nthreads = active_threads();

        let max_cols = col_mult * max_tile * nfields_per_k;
        let max_imid_stride = padded_stride(imid * max_cols);
        let max_imm1_stride = padded_stride(imm1 * max_cols);

        // Unified 4*eff_tile column layout:
        //   vw_e cols 0..2*eff_t = ve, 2*eff_t..4*eff_t = we; vw_o cols 0..2*eff_t = vo, 2*eff_t..4*eff_t = wo
        let mut ws = self.scratch.checkout::<T>();
        let (vw_e_buf, vw_o_buf) = ws.real_pair(mmax * max_imid_stride, mmax * max_imm1_stride);

        let max_rows = rows_even_for_m(0, ntrunc)
            .max(rows_odd_for_m(0, ntrunc))
            .max(1);

        let mut start = 0usize;
        while start < nt {
            let tile = (nt - start).min(max_tile);
            let eff_tile = tile * nfields_per_k;
            let cols = col_mult * eff_tile;
            let rhs_half_cols = 2 * eff_tile;
            let imid_stride = padded_stride(imid * cols);
            let imm1_stride = padded_stride(imm1 * cols);
            let work_elems = eff_tile * plane;
            let par_m = mmax * imid * cols >= PAR_WORK_THRESHOLD;

            if !self.is_computed() {
                let vt = tables.ensure_vector_for(ntrunc);
                let do_uv_m =
                    |scratch_rhs: &mut (Vec<T>, Vec<T>),
                     (m, (vwe_m, vwo_m)): (usize, (&mut [T], &mut [T]))| {
                        let (v_rhs, w_rhs) = scratch_rhs;
                        let ne = vt.v_even.rows_for_m(m, ntrunc);
                        let no = vt.v_odd.rows_for_m(m, ntrunc);
                        let m_base = spectral_offset(m, ntrunc);
                        let vwe_active = &mut vwe_m[..imid * cols];
                        let vwo_active = &mut vwo_m[..imm1 * cols];

                        match (divspec.filter(|_| has_div), vrtspec.filter(|_| has_vrt)) {
                            (Some(div), Some(vrt)) => {
                                if ne == 0 {
                                    vwe_active.fill(T::ZERO);
                                    vwo_active.fill(T::ZERO);
                                } else {
                                    for r in 0..ne {
                                        let n = m + 2 * r;
                                        let nm = m_base + 2 * r;
                                        let nf = n_factors[n];
                                        let skip = n == 0 || (n == nlat - 1 && m % 2 == 0);
                                        let row_off = r * cols;
                                        for tk in 0..tile {
                                            let (bre, bim) = if skip {
                                                (T::ZERO, T::ZERO)
                                            } else {
                                                let d = div[[start + tk, nm]];
                                                if is_grad {
                                                    (
                                                        nf * d.re,
                                                        if m == 0 { T::ZERO } else { nf * d.im },
                                                    )
                                                } else {
                                                    (
                                                        -nf * d.re,
                                                        if m == 0 { T::ZERO } else { -nf * d.im },
                                                    )
                                                }
                                            };
                                            let (ncre, ncim) = if skip {
                                                (T::ZERO, T::ZERO)
                                            } else {
                                                let v = vrt[[start + tk, nm]];
                                                (
                                                    -nf * v.re,
                                                    if m == 0 { T::ZERO } else { -nf * v.im },
                                                )
                                            };
                                            v_rhs[row_off + 2 * tk] = bre;
                                            v_rhs[row_off + 2 * tk + 1] = bim;
                                            v_rhs[row_off + rhs_half_cols + 2 * tk] = ncre;
                                            v_rhs[row_off + rhs_half_cols + 2 * tk + 1] = ncim;
                                            w_rhs[row_off + 2 * tk] = ncim;
                                            w_rhs[row_off + 2 * tk + 1] = -ncre;
                                            w_rhs[row_off + rhs_half_cols + 2 * tk] = -bim;
                                            w_rhs[row_off + rhs_half_cols + 2 * tk + 1] = bre;
                                        }
                                    }
                                    if imm1 > 0 {
                                        let v_blk = vt.v_even.block_for_m(m, ntrunc);
                                        T::faer_gemm(
                                            vwo_active,
                                            imm1,
                                            cols,
                                            Accum::Replace,
                                            v_blk,
                                            imm1,
                                            ne,
                                            false,
                                            v_rhs,
                                            ne,
                                            cols,
                                        );
                                    }
                                    if m > 0 && imid > 0 {
                                        let w_blk = vt.w_even.block_for_m(m, ntrunc);
                                        T::faer_gemm(
                                            vwe_active,
                                            imid,
                                            cols,
                                            Accum::Replace,
                                            w_blk,
                                            imid,
                                            ne,
                                            false,
                                            w_rhs,
                                            ne,
                                            cols,
                                        );
                                    } else {
                                        vwe_active.fill(T::ZERO);
                                    }
                                }

                                if no > 0 {
                                    for r in 0..no {
                                        let n = m + 1 + 2 * r;
                                        let nm = m_base + 1 + 2 * r;
                                        let nf = n_factors[n];
                                        let skip = n == nlat - 1 && m % 2 == 0;
                                        let row_off = r * cols;
                                        for tk in 0..tile {
                                            let (bre, bim) = if skip {
                                                (T::ZERO, T::ZERO)
                                            } else {
                                                let d = div[[start + tk, nm]];
                                                if is_grad {
                                                    (
                                                        nf * d.re,
                                                        if m == 0 { T::ZERO } else { nf * d.im },
                                                    )
                                                } else {
                                                    (
                                                        -nf * d.re,
                                                        if m == 0 { T::ZERO } else { -nf * d.im },
                                                    )
                                                }
                                            };
                                            let (ncre, ncim) = if skip {
                                                (T::ZERO, T::ZERO)
                                            } else {
                                                let v = vrt[[start + tk, nm]];
                                                (
                                                    -nf * v.re,
                                                    if m == 0 { T::ZERO } else { -nf * v.im },
                                                )
                                            };
                                            v_rhs[row_off + 2 * tk] = bre;
                                            v_rhs[row_off + 2 * tk + 1] = bim;
                                            v_rhs[row_off + rhs_half_cols + 2 * tk] = ncre;
                                            v_rhs[row_off + rhs_half_cols + 2 * tk + 1] = ncim;
                                            w_rhs[row_off + 2 * tk] = ncim;
                                            w_rhs[row_off + 2 * tk + 1] = -ncre;
                                            w_rhs[row_off + rhs_half_cols + 2 * tk] = -bim;
                                            w_rhs[row_off + rhs_half_cols + 2 * tk + 1] = bre;
                                        }
                                    }
                                    if imid > 0 {
                                        let v_blk = vt.v_odd.block_for_m(m, ntrunc);
                                        T::faer_gemm(
                                            vwe_active,
                                            imid,
                                            cols,
                                            Accum::Add,
                                            v_blk,
                                            imid,
                                            no,
                                            false,
                                            v_rhs,
                                            no,
                                            cols,
                                        );
                                    }
                                    if m > 0 && imm1 > 0 {
                                        let w_blk = vt.w_odd.block_for_m(m, ntrunc);
                                        T::faer_gemm(
                                            vwo_active,
                                            imm1,
                                            cols,
                                            Accum::Add,
                                            w_blk,
                                            imm1,
                                            no,
                                            false,
                                            w_rhs,
                                            no,
                                            cols,
                                        );
                                    }
                                }
                            }
                            (Some(div), None) => {
                                vwe_active.fill(T::ZERO);
                                vwo_active.fill(T::ZERO);
                                if ne > 0 {
                                    for r in 0..ne {
                                        let n = m + 2 * r;
                                        let nm = m_base + 2 * r;
                                        let nf = n_factors[n];
                                        let skip = n == 0 || (n == nlat - 1 && m % 2 == 0);
                                        let row_off = r * rhs_half_cols;
                                        for tk in 0..tile {
                                            let (bre, bim) = if skip {
                                                (T::ZERO, T::ZERO)
                                            } else {
                                                let d = div[[start + tk, nm]];
                                                if is_grad {
                                                    (
                                                        nf * d.re,
                                                        if m == 0 { T::ZERO } else { nf * d.im },
                                                    )
                                                } else {
                                                    (
                                                        -nf * d.re,
                                                        if m == 0 { T::ZERO } else { -nf * d.im },
                                                    )
                                                }
                                            };
                                            v_rhs[row_off + 2 * tk] = bre;
                                            v_rhs[row_off + 2 * tk + 1] = bim;
                                            w_rhs[row_off + 2 * tk] = -bim;
                                            w_rhs[row_off + 2 * tk + 1] = bre;
                                            if let Some(sb) = divspec_b {
                                                let (bre_b, bim_b) = if skip {
                                                    (T::ZERO, T::ZERO)
                                                } else {
                                                    let db = sb[[start + tk, nm]];
                                                    (
                                                        nf * db.re,
                                                        if m == 0 { T::ZERO } else { nf * db.im },
                                                    )
                                                };
                                                let idx = tile + tk;
                                                v_rhs[row_off + 2 * idx] = bre_b;
                                                v_rhs[row_off + 2 * idx + 1] = bim_b;
                                                w_rhs[row_off + 2 * idx] = -bim_b;
                                                w_rhs[row_off + 2 * idx + 1] = bre_b;
                                            }
                                        }
                                    }
                                    if imm1 > 0 {
                                        let v_blk = vt.v_even.block_for_m(m, ntrunc);
                                        T::faer_gemm_dst_subcols(
                                            vwo_active,
                                            imm1,
                                            cols,
                                            0,
                                            Accum::Replace,
                                            v_blk,
                                            ne,
                                            v_rhs,
                                            rhs_half_cols,
                                        );
                                    }
                                    if m > 0 && imid > 0 {
                                        let w_blk = vt.w_even.block_for_m(m, ntrunc);
                                        T::faer_gemm_dst_subcols(
                                            vwe_active,
                                            imid,
                                            cols,
                                            rhs_half_cols,
                                            Accum::Replace,
                                            w_blk,
                                            ne,
                                            w_rhs,
                                            rhs_half_cols,
                                        );
                                    }
                                }
                                if no > 0 {
                                    for r in 0..no {
                                        let n = m + 1 + 2 * r;
                                        let nm = m_base + 1 + 2 * r;
                                        let nf = n_factors[n];
                                        let skip = n == nlat - 1 && m % 2 == 0;
                                        let row_off = r * rhs_half_cols;
                                        for tk in 0..tile {
                                            let (bre, bim) = if skip {
                                                (T::ZERO, T::ZERO)
                                            } else {
                                                let d = div[[start + tk, nm]];
                                                if is_grad {
                                                    (
                                                        nf * d.re,
                                                        if m == 0 { T::ZERO } else { nf * d.im },
                                                    )
                                                } else {
                                                    (
                                                        -nf * d.re,
                                                        if m == 0 { T::ZERO } else { -nf * d.im },
                                                    )
                                                }
                                            };
                                            v_rhs[row_off + 2 * tk] = bre;
                                            v_rhs[row_off + 2 * tk + 1] = bim;
                                            w_rhs[row_off + 2 * tk] = -bim;
                                            w_rhs[row_off + 2 * tk + 1] = bre;
                                            if let Some(sb) = divspec_b {
                                                let (bre_b, bim_b) = if skip {
                                                    (T::ZERO, T::ZERO)
                                                } else {
                                                    let db = sb[[start + tk, nm]];
                                                    (
                                                        nf * db.re,
                                                        if m == 0 { T::ZERO } else { nf * db.im },
                                                    )
                                                };
                                                let idx = tile + tk;
                                                v_rhs[row_off + 2 * idx] = bre_b;
                                                v_rhs[row_off + 2 * idx + 1] = bim_b;
                                                w_rhs[row_off + 2 * idx] = -bim_b;
                                                w_rhs[row_off + 2 * idx + 1] = bre_b;
                                            }
                                        }
                                    }
                                    if imid > 0 {
                                        let v_blk = vt.v_odd.block_for_m(m, ntrunc);
                                        T::faer_gemm_dst_subcols(
                                            vwe_active,
                                            imid,
                                            cols,
                                            0,
                                            Accum::Replace,
                                            v_blk,
                                            no,
                                            v_rhs,
                                            rhs_half_cols,
                                        );
                                    }
                                    if m > 0 && imm1 > 0 {
                                        let w_blk = vt.w_odd.block_for_m(m, ntrunc);
                                        T::faer_gemm_dst_subcols(
                                            vwo_active,
                                            imm1,
                                            cols,
                                            rhs_half_cols,
                                            Accum::Replace,
                                            w_blk,
                                            no,
                                            w_rhs,
                                            rhs_half_cols,
                                        );
                                    }
                                }
                            }
                            (None, Some(vrt)) => {
                                vwe_active.fill(T::ZERO);
                                vwo_active.fill(T::ZERO);
                                if ne > 0 {
                                    for r in 0..ne {
                                        let n = m + 2 * r;
                                        let nm = m_base + 2 * r;
                                        let nf = n_factors[n];
                                        let skip = n == 0 || (n == nlat - 1 && m % 2 == 0);
                                        let row_off = r * rhs_half_cols;
                                        for tk in 0..tile {
                                            let (ncre, ncim) = if skip {
                                                (T::ZERO, T::ZERO)
                                            } else {
                                                let v = vrt[[start + tk, nm]];
                                                (
                                                    -nf * v.re,
                                                    if m == 0 { T::ZERO } else { -nf * v.im },
                                                )
                                            };
                                            v_rhs[row_off + 2 * tk] = ncre;
                                            v_rhs[row_off + 2 * tk + 1] = ncim;
                                            w_rhs[row_off + 2 * tk] = ncim;
                                            w_rhs[row_off + 2 * tk + 1] = -ncre;
                                        }
                                    }
                                    if imm1 > 0 {
                                        let v_blk = vt.v_even.block_for_m(m, ntrunc);
                                        T::faer_gemm_dst_subcols(
                                            vwo_active,
                                            imm1,
                                            cols,
                                            rhs_half_cols,
                                            Accum::Replace,
                                            v_blk,
                                            ne,
                                            v_rhs,
                                            rhs_half_cols,
                                        );
                                    }
                                    if m > 0 && imid > 0 {
                                        let w_blk = vt.w_even.block_for_m(m, ntrunc);
                                        T::faer_gemm_dst_subcols(
                                            vwe_active,
                                            imid,
                                            cols,
                                            0,
                                            Accum::Replace,
                                            w_blk,
                                            ne,
                                            w_rhs,
                                            rhs_half_cols,
                                        );
                                    }
                                }
                                if no > 0 {
                                    for r in 0..no {
                                        let n = m + 1 + 2 * r;
                                        let nm = m_base + 1 + 2 * r;
                                        let nf = n_factors[n];
                                        let skip = n == nlat - 1 && m % 2 == 0;
                                        let row_off = r * rhs_half_cols;
                                        for tk in 0..tile {
                                            let (ncre, ncim) = if skip {
                                                (T::ZERO, T::ZERO)
                                            } else {
                                                let v = vrt[[start + tk, nm]];
                                                (
                                                    -nf * v.re,
                                                    if m == 0 { T::ZERO } else { -nf * v.im },
                                                )
                                            };
                                            v_rhs[row_off + 2 * tk] = ncre;
                                            v_rhs[row_off + 2 * tk + 1] = ncim;
                                            w_rhs[row_off + 2 * tk] = ncim;
                                            w_rhs[row_off + 2 * tk + 1] = -ncre;
                                        }
                                    }
                                    if imid > 0 {
                                        let v_blk = vt.v_odd.block_for_m(m, ntrunc);
                                        T::faer_gemm_dst_subcols(
                                            vwe_active,
                                            imid,
                                            cols,
                                            rhs_half_cols,
                                            Accum::Replace,
                                            v_blk,
                                            no,
                                            v_rhs,
                                            rhs_half_cols,
                                        );
                                    }
                                    if m > 0 && imm1 > 0 {
                                        let w_blk = vt.w_odd.block_for_m(m, ntrunc);
                                        T::faer_gemm_dst_subcols(
                                            vwo_active,
                                            imm1,
                                            cols,
                                            0,
                                            Accum::Replace,
                                            w_blk,
                                            no,
                                            w_rhs,
                                            rhs_half_cols,
                                        );
                                    }
                                }
                            }
                            (None, None) => unreachable!(),
                        }
                    };

                exec_eo_m(
                    par_m,
                    vw_e_buf,
                    vw_o_buf,
                    imid_stride,
                    imm1_stride,
                    mmax,
                    &|| {
                        (
                            vec![T::ZERO; max_rows * cols],
                            vec![T::ZERO; max_rows * cols],
                        )
                    },
                    &do_uv_m,
                );
            } else {
                let ctx = UvSpecCtx {
                    vrtspec,
                    divspec,
                    divspec_b,
                    has_vrt,
                    has_div,
                    is_grad,
                    ntrunc,
                    start,
                    tile,
                    eff_tile,
                    cols,
                    rhs_half_cols,
                    mmax,
                    imid_stride,
                    imm1_stride,
                    par_m,
                };
                self.getuv_computed(tables, &ctx, &n_factors, vw_e_buf, vw_o_buf);
            }

            // Step 3: c2r + unfold (u_geo = w, v_geo = -v_theta)
            let init_uv_c2r = || {
                (
                    vec![T::complex_zero(); nfreq],
                    vec![T::complex_zero(); nfreq],
                    vec![T::complex_zero(); nfreq],
                    vec![T::complex_zero(); nfreq],
                    vec![T::ZERO; nlon],
                    vec![T::ZERO; nlon],
                    vec![T::ZERO; nlon],
                    vec![T::ZERO; nlon],
                    vec![T::complex_zero(); scratch_len],
                )
            };

            let unfold_uv_pair = |tk: usize,
                                  i: usize,
                                  cpx_ve: &mut [Complex<T>],
                                  cpx_vo: &mut [Complex<T>],
                                  cpx_we: &mut [Complex<T>],
                                  cpx_wo: &mut [Complex<T>],
                                  r_ve: &mut [T],
                                  r_vo: &mut [T],
                                  r_we: &mut [T],
                                  r_wo: &mut [T],
                                  scratch: &mut [Complex<T>],
                                  u_first: &mut [T],
                                  u_second: &mut [T],
                                  v_first: &mut [T],
                                  v_second: &mut [T]|
             -> Result<(), String> {
                for m in 0..mmax {
                    let i_e = m * imid_stride + i * cols + 2 * tk;
                    let i_o = m * imm1_stride + i * cols + 2 * tk;
                    cpx_ve[m] = Complex::new(vw_e_buf[i_e], vw_e_buf[i_e + 1]);
                    cpx_we[m] = Complex::new(
                        vw_e_buf[i_e + rhs_half_cols],
                        vw_e_buf[i_e + rhs_half_cols + 1],
                    );
                    cpx_vo[m] = Complex::new(vw_o_buf[i_o], vw_o_buf[i_o + 1]);
                    cpx_wo[m] = Complex::new(
                        vw_o_buf[i_o + rhs_half_cols],
                        vw_o_buf[i_o + rhs_half_cols + 1],
                    );
                }
                if mmax < nfreq {
                    cpx_ve[mmax..nfreq].fill(T::complex_zero());
                    cpx_vo[mmax..nfreq].fill(T::complex_zero());
                    cpx_we[mmax..nfreq].fill(T::complex_zero());
                    cpx_wo[mmax..nfreq].fill(T::complex_zero());
                }
                cpx_ve[0].im = T::ZERO;
                cpx_vo[0].im = T::ZERO;
                cpx_we[0].im = T::ZERO;
                cpx_wo[0].im = T::ZERO;
                if nlon % 2 == 0 {
                    cpx_ve[nlon / 2].im = T::ZERO;
                    cpx_vo[nlon / 2].im = T::ZERO;
                    cpx_we[nlon / 2].im = T::ZERO;
                    cpx_wo[nlon / 2].im = T::ZERO;
                }
                run_c2r(c2r.as_ref(), cpx_ve, r_ve, scratch, "c2r ve failed")?;
                run_c2r(c2r.as_ref(), cpx_vo, r_vo, scratch, "c2r vo failed")?;
                run_c2r(c2r.as_ref(), cpx_we, r_we, scratch, "c2r we failed")?;
                run_c2r(c2r.as_ref(), cpx_wo, r_wo, scratch, "c2r wo failed")?;
                if !south_to_north {
                    for j in 0..nlon {
                        let ve_v = r_ve[j];
                        let vo_v = r_vo[j];
                        let we_v = r_we[j];
                        let wo_v = r_wo[j];
                        u_first[j] = we_v + wo_v;
                        u_second[j] = we_v - wo_v;
                        v_first[j] = -(ve_v + vo_v);
                        v_second[j] = -(ve_v - vo_v);
                    }
                } else {
                    for j in 0..nlon {
                        let ve_v = r_ve[j];
                        let vo_v = r_vo[j];
                        let we_v = r_we[j];
                        let wo_v = r_wo[j];
                        u_second[j] = we_v + wo_v;
                        u_first[j] = we_v - wo_v;
                        v_second[j] = -(ve_v + vo_v);
                        v_first[j] = -(ve_v - vo_v);
                    }
                }
                Ok(())
            };

            let unfold_uv_eq = |tk: usize,
                                cpx_ve: &mut [Complex<T>],
                                cpx_we: &mut [Complex<T>],
                                r_ve: &mut [T],
                                r_we: &mut [T],
                                scratch: &mut [Complex<T>],
                                u_eq: &mut [T],
                                v_eq: &mut [T]|
             -> Result<(), String> {
                let i = imid - 1;
                for m in 0..mmax {
                    let i_e = m * imid_stride + i * cols + 2 * tk;
                    cpx_ve[m] = Complex::new(vw_e_buf[i_e], vw_e_buf[i_e + 1]);
                    cpx_we[m] = Complex::new(
                        vw_e_buf[i_e + rhs_half_cols],
                        vw_e_buf[i_e + rhs_half_cols + 1],
                    );
                }
                if mmax < nfreq {
                    cpx_ve[mmax..nfreq].fill(T::complex_zero());
                    cpx_we[mmax..nfreq].fill(T::complex_zero());
                }
                cpx_ve[0].im = T::ZERO;
                cpx_we[0].im = T::ZERO;
                if nlon % 2 == 0 {
                    cpx_ve[nlon / 2].im = T::ZERO;
                    cpx_we[nlon / 2].im = T::ZERO;
                }
                run_c2r(c2r.as_ref(), cpx_ve, r_ve, scratch, "c2r ve eq failed")?;
                run_c2r(c2r.as_ref(), cpx_we, r_we, scratch, "c2r we eq failed")?;
                u_eq.copy_from_slice(r_we);
                for j in 0..nlon {
                    v_eq[j] = -r_ve[j];
                }
                Ok(())
            };

            let run_unfold_field_par =
                |ek: usize, u_out: &mut [T], v_out: &mut [T]| -> Result<(), String> {
                    let eq_off = if is_odd_nlat { nlon } else { 0 };
                    let (u1, u_rest) = u_out.split_at_mut(imm1 * nlon);
                    let (u_eq, u2) = u_rest.split_at_mut(eq_off);
                    let (v1, v_rest) = v_out.split_at_mut(imm1 * nlon);
                    let (v_eq, v2) = v_rest.split_at_mut(eq_off);
                    let mut row_quads: Vec<((&mut [T], &mut [T]), (&mut [T], &mut [T]))> = u1
                        .chunks_mut(nlon)
                        .zip(u2.chunks_mut(nlon).rev())
                        .zip(v1.chunks_mut(nlon).zip(v2.chunks_mut(nlon).rev()))
                        .collect();
                    try_par_slice_mut_init(
                        &mut row_quads,
                        1,
                        init_uv_c2r,
                        |st, i, ((ur1, ur2), (vr1, vr2))| {
                            let (cpx_ve, cpx_vo, cpx_we, cpx_wo, r_ve, r_vo, r_we, r_wo, scratch) =
                                st;
                            unfold_uv_pair(
                                ek, i, cpx_ve, cpx_vo, cpx_we, cpx_wo, r_ve, r_vo, r_we, r_wo,
                                scratch, ur1, ur2, vr1, vr2,
                            )
                        },
                    )?;
                    if is_odd_nlat {
                        let (mut cpx_ve, _, mut cpx_we, _, mut r_ve, _, mut r_we, _, mut scratch) =
                            init_uv_c2r();
                        unfold_uv_eq(
                            ek,
                            &mut cpx_ve,
                            &mut cpx_we,
                            &mut r_ve,
                            &mut r_we,
                            &mut scratch,
                            u_eq,
                            v_eq,
                        )?;
                    }
                    Ok(())
                };

            let run_unfold_field_seq = |ek: usize,
                                        st: &mut (
                Vec<Complex<T>>,
                Vec<Complex<T>>,
                Vec<Complex<T>>,
                Vec<Complex<T>>,
                Vec<T>,
                Vec<T>,
                Vec<T>,
                Vec<T>,
                Vec<Complex<T>>,
            ),
                                        u_out: &mut [T],
                                        v_out: &mut [T]|
             -> Result<(), String> {
                let (cpx_ve, cpx_vo, cpx_we, cpx_wo, r_ve, r_vo, r_we, r_wo, scratch) = st;
                let eq_off = if is_odd_nlat { nlon } else { 0 };
                let (u1, u_rest) = u_out.split_at_mut(imm1 * nlon);
                let (u_eq, u2) = u_rest.split_at_mut(eq_off);
                let (v1, v_rest) = v_out.split_at_mut(imm1 * nlon);
                let (v_eq, v2) = v_rest.split_at_mut(eq_off);
                for (i, ((ur1, ur2), (vr1, vr2))) in u1
                    .chunks_mut(nlon)
                    .zip(u2.chunks_mut(nlon).rev())
                    .zip(v1.chunks_mut(nlon).zip(v2.chunks_mut(nlon).rev()))
                    .enumerate()
                {
                    unfold_uv_pair(
                        ek, i, cpx_ve, cpx_vo, cpx_we, cpx_wo, r_ve, r_vo, r_we, r_wo, scratch,
                        ur1, ur2, vr1, vr2,
                    )?;
                }
                if is_odd_nlat {
                    unfold_uv_eq(ek, cpx_ve, cpx_we, r_ve, r_we, scratch, u_eq, v_eq)?;
                }
                Ok(())
            };

            let u_tile = &mut out_u[start * plane..(start + tile) * plane];
            let v_tile = &mut out_v[start * plane..(start + tile) * plane];
            let mut bu_tile = out_bu
                .as_deref_mut()
                .map(|s| &mut s[start * plane..(start + tile) * plane]);
            let mut bv_tile = out_bv
                .as_deref_mut()
                .map(|s| &mut s[start * plane..(start + tile) * plane]);

            if work_elems >= PAR_WORK_THRESHOLD {
                if eff_tile >= nthreads || eff_tile >= 8 {
                    if let (Some(bu_t), Some(bv_t)) =
                        (bu_tile.as_deref_mut(), bv_tile.as_deref_mut())
                    {
                        try_par_zip4_chunks_mut_init(
                            u_tile,
                            plane,
                            v_tile,
                            plane,
                            bu_t,
                            plane,
                            bv_t,
                            plane,
                            init_uv_c2r,
                            |st, tk, au_out, av_out, bu_out, bv_out| {
                                run_unfold_field_seq(tk, st, au_out, av_out)?;
                                run_unfold_field_seq(tile + tk, st, bu_out, bv_out)
                            },
                        )?;
                    } else {
                        try_par_zip2_chunks_mut_init(
                            u_tile,
                            plane,
                            v_tile,
                            plane,
                            init_uv_c2r,
                            |st, tk, u_out, v_out| run_unfold_field_seq(tk, st, u_out, v_out),
                        )?;
                    }
                } else {
                    for (tk, (u_out, v_out)) in u_tile
                        .chunks_mut(plane)
                        .zip(v_tile.chunks_mut(plane))
                        .enumerate()
                    {
                        run_unfold_field_par(tk, u_out, v_out)?;
                    }
                    if let (Some(bu_t), Some(bv_t)) =
                        (bu_tile.as_deref_mut(), bv_tile.as_deref_mut())
                    {
                        for (tk, (bu_out, bv_out)) in bu_t
                            .chunks_mut(plane)
                            .zip(bv_t.chunks_mut(plane))
                            .enumerate()
                        {
                            run_unfold_field_par(tile + tk, bu_out, bv_out)?;
                        }
                    }
                }
            } else {
                let mut st = init_uv_c2r();
                for (tk, (u_out, v_out)) in u_tile
                    .chunks_mut(plane)
                    .zip(v_tile.chunks_mut(plane))
                    .enumerate()
                {
                    run_unfold_field_seq(tk, &mut st, u_out, v_out)?;
                }
                if let (Some(bu_t), Some(bv_t)) = (bu_tile.as_deref_mut(), bv_tile.as_deref_mut()) {
                    for (tk, (bu_out, bv_out)) in bu_t
                        .chunks_mut(plane)
                        .zip(bv_t.chunks_mut(plane))
                        .enumerate()
                    {
                        run_unfold_field_seq(tile + tk, &mut st, bu_out, bv_out)?;
                    }
                }
            }

            start += tile;
        }
        Ok(())
    }
}

/// Selects the precision-specific tables and FFT cache of a `FullGridEngine` for a float type.
///
/// No direct Fortran counterpart; in SPHEREPACK the single and double precision variants are
/// separate compiled routines with their own workspace arrays.
pub trait TypedTables: FaerGemmFloat {
    /// Return the lazily initialized parity-split Legendre tables for this precision.
    fn get_tables(engine: &FullGridEngine) -> Result<&ParityHarmonicTables<Self>, String>;
    /// Return the real-FFT plan cache for this precision.
    fn get_fft(engine: &FullGridEngine) -> &FftCache<Self>;
}

/// Single-precision tables (built on first use from `nlat`, `nlon` and `gridtype`) and FFT cache.
impl TypedTables for f32 {
    #[inline]
    fn get_tables(engine: &FullGridEngine) -> Result<&ParityHarmonicTables<Self>, String> {
        engine
            .tables_f32
            .get_or_init(|| {
                ParityHarmonicTables::<f32>::new_with_max_ntrunc(
                    engine.nlat,
                    engine.nlon,
                    engine.gridtype,
                    engine.max_ntrunc,
                )
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    #[inline]
    fn get_fft(engine: &FullGridEngine) -> &FftCache<Self> {
        &engine.fft_f32
    }
}

/// Double-precision tables (built on first use from `nlat`, `nlon`, `gridtype` and `max_ntrunc`) and FFT cache.
impl TypedTables for f64 {
    #[inline]
    fn get_tables(engine: &FullGridEngine) -> Result<&ParityHarmonicTables<Self>, String> {
        engine
            .tables_f64
            .get_or_init(|| {
                ParityHarmonicTables::<f64>::new_with_max_ntrunc(
                    engine.nlat,
                    engine.nlon,
                    engine.gridtype,
                    engine.max_ntrunc,
                )
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    #[inline]
    fn get_fft(engine: &FullGridEngine) -> &FftCache<Self> {
        &engine.fft_f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_grid_engine_accepts_high_resolution_climate_grids() {
        // T1279 Gaussian grid (~3.3M points)
        let t1279 = FullGridEngine::new(
            2560,
            1280,
            6_371_200.0,
            GridType::Gaussian,
            "computed".to_string(),
            Some(0),
        );
        assert!(
            t1279.is_ok(),
            "T1279 grid should be accepted: {:?}",
            t1279.err()
        );

        // 4 km global grid (~50M points)
        let global_4km = FullGridEngine::new(
            10_000,
            5_000,
            6_371_200.0,
            GridType::Regular,
            "computed".to_string(),
            Some(0),
        );
        assert!(
            global_4km.is_ok(),
            "4 km global grid should be accepted: {:?}",
            global_4km.err()
        );
    }

    #[test]
    fn full_grid_engine_rejects_oversized_dimensions_and_plane() {
        let bad_nlon = FullGridEngine::new(
            MAX_NLON + 1,
            4,
            6_371_200.0,
            GridType::Regular,
            "computed".to_string(),
            Some(0),
        );
        assert!(bad_nlon.is_err());

        let bad_nlat = FullGridEngine::new(
            8,
            MAX_NLAT + 1,
            6_371_200.0,
            GridType::Regular,
            "computed".to_string(),
            Some(0),
        );
        assert!(bad_nlat.is_err());

        // Individual dimensions within bounds, but product nlat * nlon exceeds MAX_GRID_POINTS.
        let bad_plane = FullGridEngine::new(
            MAX_NLON,
            MAX_NLAT,
            6_371_200.0,
            GridType::Regular,
            "computed".to_string(),
            Some(0),
        );
        assert!(bad_plane.is_err());

        let overflow = FullGridEngine::new(
            usize::MAX,
            usize::MAX,
            6_371_200.0,
            GridType::Regular,
            "computed".to_string(),
            Some(0),
        );
        assert!(overflow.is_err());
    }

    #[test]
    fn test_compute_tile_size_with_budget_bounds() {
        assert_eq!(
            compute_tile_size_with_budget(1024, 0, MAX_ANALYSIS_SCRATCH_BYTES),
            0
        );
        assert_eq!(
            compute_tile_size_with_budget(0, 64, MAX_ANALYSIS_SCRATCH_BYTES),
            MAX_TILE_SIZE
        );
        assert_eq!(
            compute_tile_size_with_budget(1024, 12, MAX_ANALYSIS_SCRATCH_BYTES),
            12
        );
        assert_eq!(
            compute_tile_size_with_budget(usize::MAX, 16, MAX_ANALYSIS_SCRATCH_BYTES),
            1
        );
        assert_eq!(compute_tile_size_with_budget(1024, 16, 0), 1);
    }

    #[test]
    fn test_parse_scratch_budget_mb() {
        assert_eq!(
            parse_scratch_budget_mb(None, MAX_SYNTHESIS_SCRATCH_BYTES),
            MAX_SYNTHESIS_SCRATCH_BYTES
        );
        assert_eq!(
            parse_scratch_budget_mb(Some("128"), MAX_SYNTHESIS_SCRATCH_BYTES),
            128 * 1024 * 1024
        );
        assert_eq!(
            parse_scratch_budget_mb(Some("  64 \n"), MAX_SYNTHESIS_SCRATCH_BYTES),
            64 * 1024 * 1024
        );
        assert_eq!(
            parse_scratch_budget_mb(Some("0"), MAX_SYNTHESIS_SCRATCH_BYTES),
            MAX_SYNTHESIS_SCRATCH_BYTES
        );
        assert_eq!(
            parse_scratch_budget_mb(Some("-32"), MAX_SYNTHESIS_SCRATCH_BYTES),
            MAX_SYNTHESIS_SCRATCH_BYTES
        );
        assert_eq!(
            parse_scratch_budget_mb(Some("abc"), MAX_SYNTHESIS_SCRATCH_BYTES),
            MAX_SYNTHESIS_SCRATCH_BYTES
        );
        assert_eq!(
            parse_scratch_budget_mb(
                Some("999999999999999999999999"),
                MAX_SYNTHESIS_SCRATCH_BYTES
            ),
            MAX_SYNTHESIS_SCRATCH_BYTES
        );
    }

    #[test]
    fn test_n320_f64_tile_sizes_synthesis_and_analysis() {
        // N320 Gaussian grid: nlat = 640, nlon = 1280, imid = imm1 = 320, f64 (8 bytes).
        let nlat = 640usize;
        let nlon = 1280usize;
        let imid = nlat / 2;
        let imm1 = nlat / 2;
        let nfreq = nlon / 2 + 1;
        let plane = nlat * nlon;
        let elem_bytes = std::mem::size_of::<f64>();
        let nt = 32usize;

        // N320 T639 synthesis vector (getuv / getgrad): mmax = 640, col_mult = 4.
        let mmax_639 = 640usize;
        let syn_vec_single =
            full_vector_synthesis_per_field_bytes(mmax_639, imid, imm1, 4, 1, elem_bytes);
        assert_eq!(syn_vec_single, 12_500 * 1024 * 1024 / 1000); // 12.50 MiB = 13_107_200 bytes
        let max_tile_syn_single =
            compute_tile_size_with_budget(syn_vec_single, nt, MAX_SYNTHESIS_SCRATCH_BYTES);
        assert!(
            max_tile_syn_single >= 8,
            "expected N320 f64 synthesis vector max_tile >= 8, got {max_tile_syn_single}"
        );

        // Paired synthesis vector (nfields_per_k = 2) also stays >= 8 under 256 MiB.
        let syn_vec_pair =
            full_vector_synthesis_per_field_bytes(mmax_639, imid, imm1, 4, 2, elem_bytes);
        let max_tile_syn_pair =
            compute_tile_size_with_budget(syn_vec_pair, nt, MAX_SYNTHESIS_SCRATCH_BYTES);
        assert!(
            max_tile_syn_pair >= 8,
            "expected N320 f64 paired synthesis vector max_tile >= 8, got {max_tile_syn_pair}"
        );

        // Verify the old overcounted synthesis formula collapsed to 1 under 64 MiB.
        let old_syn_vec = (4 * plane + 2 * 4 * mmax_639 * imid + 4 * nlat * nfreq) * elem_bytes;
        assert_eq!(
            compute_tile_size_with_budget(old_syn_vec, nt, MAX_ANALYSIS_SCRATCH_BYTES),
            1
        );

        // N320 T319 analysis vector (getvrtdivspec): mmax = 320, ntrunc = 319.
        let mmax_319 = 320usize;
        let spec_len_319 = spectral_offset(mmax_319, 319);
        let ana_vec_single =
            vector_analysis_per_field_bytes(mmax_319, imid, imm1, spec_len_319, 2, elem_bytes);
        let max_tile_ana_single =
            compute_tile_size_with_budget(ana_vec_single, nt, MAX_ANALYSIS_SCRATCH_BYTES);
        assert!(
            max_tile_ana_single >= 4,
            "expected N320 T319 f64 single-component analysis vector max_tile >= 4, got {max_tile_ana_single}"
        );

        let ana_vec_vrtdiv =
            vector_analysis_per_field_bytes(mmax_319, imid, imm1, spec_len_319, 4, elem_bytes);
        let max_tile_ana_vrtdiv =
            compute_tile_size_with_budget(ana_vec_vrtdiv, nt, MAX_ANALYSIS_SCRATCH_BYTES);
        assert!(
            max_tile_ana_vrtdiv >= 3,
            "expected N320 T319 f64 VrtDiv analysis vector max_tile >= 3, got {max_tile_ana_vrtdiv}"
        );

        // Verify the old overcounted analysis formula collapsed to 1 under 64 MiB.
        let old_ana_vec =
            (4 * nlat * nlon + 8 * mmax_319 * imid * 2 + 4 * nlat * nfreq) * elem_bytes;
        assert_eq!(
            compute_tile_size_with_budget(old_ana_vec, nt, MAX_ANALYSIS_SCRATCH_BYTES),
            1
        );

        // N320 scalar analysis (T639) also stays >= 4 under 64 MiB.
        let spec_len_639 = spectral_offset(mmax_639, 639);
        let ana_scalar =
            scalar_analysis_per_field_bytes(mmax_639, imid, imm1, spec_len_639, elem_bytes);
        let max_tile_ana_scalar =
            compute_tile_size_with_budget(ana_scalar, nt, MAX_ANALYSIS_SCRATCH_BYTES);
        assert!(
            max_tile_ana_scalar >= 4,
            "expected N320 T639 f64 scalar analysis max_tile >= 4, got {max_tile_ana_scalar}"
        );

        // N320 scalar synthesis (T639) hits MAX_TILE_SIZE under 256 MiB.
        let syn_scalar = scalar_synthesis_per_field_bytes(mmax_639, imid, imm1, 1, elem_bytes);
        let max_tile_syn_scalar =
            compute_tile_size_with_budget(syn_scalar, nt, MAX_SYNTHESIS_SCRATCH_BYTES);
        assert_eq!(max_tile_syn_scalar, MAX_TILE_SIZE);
    }

    #[test]
    fn test_dirty_output_buffers_zero_untouched_spectral_entries() {
        // nlat = 16, nlon = 12 => mmax_scalar = 7 < 16 and mmax_vector = 6 < 16,
        // exercising m >= mmax tail zeroing plus n = 0 and (n = nlat - 1, m even) rules.
        let nlat = 16usize;
        let nlon = 12usize;
        let ntrunc = nlat - 1;
        let nmdim = crate::spectral::nmdim_from_ntrunc(ntrunc);
        let nt = 2usize;

        let u_data: Vec<f64> = (0..nt * nlat * nlon)
            .map(|i| ((i as f64) * 0.37).sin())
            .collect();
        let v_data: Vec<f64> = (0..nt * nlat * nlon)
            .map(|i| ((i as f64) * 0.53).cos())
            .collect();
        let u_view = ndarray::ArrayView3::from_shape((nt, nlat, nlon), &u_data).expect("u view");
        let v_view = ndarray::ArrayView3::from_shape((nt, nlat, nlon), &v_data).expect("v view");
        let sentinel = Complex::new(999.0_f64, -777.0_f64);

        for gridtype in [GridType::Regular, GridType::Gaussian] {
            for legfunc in ["stored", "computed"] {
                let engine =
                    FullGridEngine::new(nlon, nlat, 6.3712e6, gridtype, legfunc.to_string(), None)
                        .expect("engine");

                let mut clean_s = vec![Complex::new(0.0_f64, 0.0); nt * nmdim];
                let mut dirty_s = vec![sentinel; nt * nmdim];
                engine
                    .grdtospec(&u_view, &mut clean_s, ntrunc, false)
                    .expect("clean grdtospec");
                engine
                    .grdtospec(&u_view, &mut dirty_s, ntrunc, false)
                    .expect("dirty grdtospec");
                assert_eq!(dirty_s, clean_s);

                let mmax_s = nlat.min(nlon / 2 + 1);
                let active_s = spectral_offset(mmax_s, ntrunc);
                for row in dirty_s.chunks(nmdim) {
                    assert!(row[active_s..].iter().all(|&c| c == Complex::new(0.0, 0.0)));
                }

                let mut clean_v = vec![Complex::new(0.0_f64, 0.0); nt * nmdim];
                let mut clean_d = vec![Complex::new(0.0_f64, 0.0); nt * nmdim];
                let mut dirty_v = vec![sentinel; nt * nmdim];
                let mut dirty_d = vec![sentinel; nt * nmdim];
                engine
                    .getvrtdivspec(
                        &u_view,
                        &v_view,
                        Some(&mut clean_v),
                        Some(&mut clean_d),
                        ntrunc,
                        false,
                        VectorMode::VrtDiv,
                    )
                    .expect("clean getvrtdivspec");
                engine
                    .getvrtdivspec(
                        &u_view,
                        &v_view,
                        Some(&mut dirty_v),
                        Some(&mut dirty_d),
                        ntrunc,
                        false,
                        VectorMode::VrtDiv,
                    )
                    .expect("dirty getvrtdivspec");
                assert_eq!(dirty_v, clean_v);
                assert_eq!(dirty_d, clean_d);

                let mmax_v = nlat.min((nlon + 1) / 2);
                let active_v = spectral_offset(mmax_v, ntrunc);
                for row in dirty_v.chunks(nmdim).chain(dirty_d.chunks(nmdim)) {
                    assert_eq!(row[0], Complex::new(0.0, 0.0));
                    assert!(row[active_v..].iter().all(|&c| c == Complex::new(0.0, 0.0)));
                }
            }
        }
    }
}
