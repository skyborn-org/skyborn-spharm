//! Packed reduced-Gaussian grid scalar and vector spherical-harmonic transforms.
//!
//! Derived from NCAR SPHEREPACK 3.2 (J. Adams and P. Swarztrauber), see LICENSE.spherepack.
//!
//! This module is the Rust port of the direct transforms for packed reduced Gaussian
//! grids in `fortran_ref/src/reduced_gaussian_scalar.f90` (C entry points in
//! `reduced_bindings.f90`). As in the Fortran, the spectral coefficient convention is the
//! same as the existing Spharmt Gaussian backend, but the rectangular longitude FFT is
//! replaced by a row-wise real FFT over each reduced latitude circle (length `pl[j]`).
//!
//! # Grid and spectral layout
//!
//! - `pl[j]` is the number of longitudes on latitude ring `j`; rings are ordered north to
//!   south (`j = 0` is the northernmost Gaussian latitude, `j = nlat - 1` the southernmost).
//! - A packed field holds `npoints = sum(pl)` values: ring 0 first, then ring 1, and so on
//!   (Fortran `ngptot`, with `offsets(j + 1) = offsets(j) + pl(j)`).
//! - Grid arrays are C-order `(nt, npoints)`, so field `k` is contiguous. This is the same
//!   memory order as the Fortran `datagrid(ngptot, nt)`.
//! - Spectral arrays are C-order `(nt, nmdim)` with `nmdim = (ntrunc + 1) * (ntrunc + 2) / 2`,
//!   ordered by zonal wavenumber `m` and then total degree `n >= m`. The 0-based index is
//!   `spectral_offset(m, ntrunc) + (n - m)`; the Fortran 1-based index is
//!   `nm = m * (2 * ntrunc - m + 3) / 2 + n - m + 1`.
//! - `south_to_north = true` means the packed buffer lists the rings from south to north
//!   (ring order reversed, longitude order inside a ring unchanged); see `row_range`.
//!
//! # Algorithm
//!
//! - Analysis (`grdtospec`, `getvrtdivspec`): a real FFT of length `pl[j]` on every ring,
//!   scaled by `1 / pl[j]`, keeps wavenumbers `m <= min(ntrunc, pl[j] / 2)`. A ring with
//!   `2 * m > pl[j]` contributes nothing to wavenumber `m` (the Fortran test
//!   `2 * m <= row_nlon`), which is equivalent to zero padding the ring spectrum to the common
//!   Fourier truncation `ntrunc`. The Legendre analysis for each `m` then sums over rings with
//!   the Gaussian weights `w_j` and the orthonormal associated Legendre functions
//!   `P_n^m(cos theta_j)`.
//! - Synthesis (`spectogrd`, `getgrad`): for each ring and each `m <= min(ntrunc, pl[j] / 2)`,
//!   a Legendre sum over `n` gives the ring Fourier coefficient, and an inverse real FFT of
//!   length `pl[j]` produces the ring values.
//! - The Gaussian grid is symmetric about the equator, and
//!   `P_n^m(-mu) = (-1)^(n - m) P_n^m(mu)`. When `pl` is symmetric (`pl[j] == pl[nlat - 1 - j]`)
//!   the northern and southern rings of a pair are therefore combined into an even and an odd
//!   part (sum and difference), split by the parity of `n - m`, so that each wavenumber needs
//!   one matrix product per parity. The Fortran `spectogrd` and `getgrad` use the same
//!   parity trick; the Fortran analysis routines loop over all rings instead.
//! - When `pl` is not symmetric, every routine falls back to a per-field, per-ring loop.
//!
//! # Fortran counterparts
//!
//! - `reduced_gaussian_grdtospec` -> `ReducedEngine::grdtospec`
//! - `reduced_gaussian_spectogrd` / `_spectogrd_pair` -> `spectogrd` / `spectogrd_pair`
//! - `reduced_gaussian_getgrad` / `_getgrad_pair` -> `getgrad` / `getgrad_pair`
//! - `reduced_gaussian_getvrtdivspec`, `_getvrtspec`, `_getdivspec` and
//!   `_getvecspec_component` -> `getvrtdivspec` with `VectorMode::{VrtDiv, VrtOnly, DivOnly}`
//! - `reduced_gaussian_build_fft_wsave` (`hrffti` tables per call) -> `FftCache` plans
//! - `reduced_gaussian_legendre_basis` and `_legendre_derivative_basis` -> the parity-split
//!   tables of `spharm_math::ReducedRowBasis` (`ensure_basis`, `ensure_dbasis`)
//! - `getuv` has no direct Fortran counterpart in `reduced_gaussian_scalar.f90`.
//!
//! # Differences from Fortran
//!
//! - 0-based indexing, generic `f32`/`f64` storage (`TypedReducedBasis`); intermediate sums are
//!   accumulated in `f64` where the Fortran uses `double precision`.
//! - `rustfft`/`realfft` real FFTs (normalization applied explicitly) instead of `hrfftf`/`hrfftb`,
//!   so the Fortran factors `2.0` and `0.5` that compensate the `hrfft` packing are not needed.
//! - C-order `(nt, npoints)` and `(nt, nmdim)` layouts, a batch dimension `nt` handled in tiles,
//!   `rayon` parallelism instead of OpenMP, and the `south_to_north` buffer-order flag.
//! - The Gaussian weights, `sin(theta)` and Legendre bases come from `ReducedRowBasis` instead of
//!   being passed in as arguments, and errors are returned as `Err(String)` instead of `ierror`.
use std::sync::OnceLock;

use faer::Accum;
use num_complex::Complex;
use numpy::ndarray;
use spharm_math::alloc::{try_vec_filled, try_vec_with_capacity};
use spharm_math::parallel::{
    active_threads, par_chunks_mut, par_slice_mut_init, par_zip2_chunks_mut,
    par_zip2_chunks_mut_init, par_zip4_chunks_mut, par_zip4_chunks_mut_init,
    try_par_chunks_mut_init, try_par_slice_mut_init, try_par_zip2_chunks_mut_init,
    try_par_zip4_chunks_mut_init,
};
use spharm_math::ReducedRowBasis;

use crate::engine::{
    analysis_scratch_budget_bytes, compute_tile_size_with_budget, padded_stride,
    scalar_analysis_per_field_bytes, scalar_synthesis_per_field_bytes, split_triangular_mut,
    synthesis_scratch_budget_bytes, vector_analysis_per_field_bytes, FaerGemmFloat, VectorMode,
    PAR_WORK_THRESHOLD,
};
use crate::fft::{run_c2r, run_r2c, FftCache, FftPair};
use crate::precision::ShtFloat;
use crate::scratch::PrecisionScratchPools;
use crate::spectral::{
    apply_invlap_batch, build_invlap_factors, nmdim_from_ntrunc, spectral_offset,
};

/// Maximum number of latitude rings permitted in a reduced Gaussian grid.
pub const MAX_REDUCED_NLAT: usize = 65_536;

/// Maximum total number of grid points (`sum(pl)`) permitted in a reduced Gaussian grid.
///
/// Accommodates ultra-high-resolution atmospheric grids (such as ECMWF O1280 at 6.6M points,
/// O2560 at 26.3M points, and O5120 at ~105M points) while rejecting unbounded allocation requests.
pub const MAX_REDUCED_NPOINTS: usize = 200_000_000;

/// Effective `npoints` cap bounded by both [`MAX_REDUCED_NPOINTS`] and
/// `isize::MAX / std::mem::size_of::<f64>()`.
#[inline]
pub const fn max_reduced_npoints() -> usize {
    let f64_cap = (isize::MAX as usize) / std::mem::size_of::<f64>();
    if MAX_REDUCED_NPOINTS < f64_cap {
        MAX_REDUCED_NPOINTS
    } else {
        f64_cap
    }
}

/// Tile-scoped scratch bytes per field for reduced-grid vector synthesis (`getuv`, `getgrad_batch`):
/// `sp_e`, `sp_o`, `sdp_e`, `sdp_o` (`2 * col_mult * mmax * (imid + imm1) * nfields_per_k`).
#[inline]
fn reduced_vector_synthesis_per_field_bytes(
    mmax: usize,
    imid: usize,
    imm1: usize,
    col_mult: usize,
    nfields_per_k: usize,
    elem_bytes: usize,
) -> usize {
    2usize
        .saturating_mul(col_mult)
        .saturating_mul(mmax)
        .saturating_mul(imid.saturating_add(imm1))
        .saturating_mul(nfields_per_k)
        .saturating_mul(elem_bytes)
}

/// Cached per-row real FFT plans and maximum scratch lengths for [`ReducedEngine`].
pub struct ReducedRowPlans<T: ShtFloat> {
    plans: Vec<FftPair<T>>,
    max_r2c_scratch: usize,
    max_c2r_scratch: usize,
}

/// Engine for scalar and vector transforms on one packed reduced Gaussian grid.
///
/// Holds the row lengths `pl` (north to south), the packed-buffer offsets, the sphere radius
/// and lazily built per-precision Legendre bases and FFT plans.
///
/// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_fft_cache_mod and the per-call
/// setup in each `reduced_gaussian_*` subroutine (`offsets`, `symmetric_pl`, `pair_count`).
///
/// Difference from Fortran: the Fortran recomputes `offsets`, `symmetric_pl` and the FFT
/// tables (`hrffti`) on every call and deliberately keeps no process-wide cache. Here the
/// engine is built once; the Legendre basis (`OnceLock`) and the FFT plans per row length
/// (`FftCache`) are created lazily and reused across calls.
pub struct ReducedEngine {
    /// Number of longitudes on each latitude ring, ordered north to south (Fortran `pl(nlat)`).
    pub pl: Vec<usize>,
    /// Start of each ring in a north-to-south packed field, length `nlat + 1`
    /// (Fortran `offsets(nlat + 1)`: `offsets(1) = 0`, `offsets(j + 1) = offsets(j) + pl(j)`).
    pub offsets: Vec<usize>,
    /// Same as `offsets` but accumulated over the rings in reverse order (south to north);
    /// used when the packed buffer is stored south to north. No direct Fortran counterpart.
    pub s2n_offsets: Vec<usize>,
    /// Number of Gaussian latitude rings (Fortran `nlat`).
    pub nlat: usize,
    /// Total number of grid points per field, `sum(pl)` (Fortran `ngptot` / `total`).
    pub npoints: usize,
    /// Sphere radius used to scale gradients, vorticity and divergence (Fortran `rsphere`).
    pub rsphere: f64,
    /// Legendre-function mode label, validated to be `stored` or `computed` in `new`.
    /// No direct Fortran counterpart; it is not read elsewhere in this file.
    pub legfunc: String,
    /// True when `pl[j] == pl[nlat - 1 - j]` for every north/south ring pair
    /// (Fortran `symmetric_pl`); enables the even/odd (parity) fast path.
    pub symmetric_pl: bool,
    /// True when `pl` is non-decreasing over the northern-hemisphere rings (`pl[j] >= pl[j - 1]`).
    /// No direct Fortran counterpart; it allows skipping the rings with `2 * m > pl[j]` through
    /// `first_pair_for_m` (compare the Fortran `first_pair_for_m(0:ntrunc)` in `getvrtdivspec`).
    pub is_nh_monotonic: bool,
    /// Precomputed `first_pair_for_m(nlat - 1)` table for symmetric monotonic grids.
    first_pair_full: Vec<usize>,
    // Lazily built Legendre row bases (Gaussian weights, sin(theta), parity-split P and dP/dtheta)
    // for each storage precision, and FFT plan caches for each precision.
    basis_f32: OnceLock<Result<ReducedRowBasis<f32>, String>>,
    basis_f64: OnceLock<Result<ReducedRowBasis<f64>, String>>,
    plans_f32: OnceLock<ReducedRowPlans<f32>>,
    plans_f64: OnceLock<ReducedRowPlans<f64>>,
    fft_f32: FftCache<f32>,
    fft_f64: FftCache<f64>,
    /// Thread-safe per-precision pools of reusable tile scratch workspaces.
    scratch: PrecisionScratchPools,
}

/// Construction, ring-offset helpers and the packed reduced-Gaussian transforms.
impl ReducedEngine {
    /// Validate the row lengths and build the packed-buffer offset tables.
    ///
    /// # Arguments
    /// - `pl`: points per latitude ring, north to south (Fortran `pl(nlat)`); `nlat = pl.len()`.
    /// - `rsphere`: sphere radius, must be positive and finite (Fortran `rsphere`).
    /// - `legfunc`: `stored` or `computed`.
    ///
    /// # Errors
    /// - `pl.len() < 3` (Fortran `ierror = 1`, `nlat < 3`).
    /// - any `pl[j] < 4`.
    /// - `rsphere <= 0` or not finite (Fortran `ierror = 4` or `5` in the vector routines).
    /// - `legfunc` is neither `stored` nor `computed`.
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / per-call setup of reduced_gaussian_grdtospec
    /// (`offsets`, `total`, `max_nlon`) and reduced_gaussian_spectogrd (`symmetric_pl`, `pair_count`).
    ///
    /// Difference from Fortran: the Fortran only rejects `pl(j) < 1` and `nlat < 3` per call; this
    /// constructor requires `pl[j] >= 4` and checks `rsphere` once. The check `total == ngptot`
    /// (Fortran `ierror = 4`, `5` or `6` depending on the routine) is not repeated per call here;
    /// the grid arrays passed to the transforms are expected to have `npoints` columns.
    pub fn new(pl: Vec<usize>, rsphere: f64, legfunc: String) -> Result<Self, String> {
        if pl.len() < 3 {
            return Err(format!("pl must contain at least 3 rows, got {}", pl.len()));
        }
        if pl.iter().any(|&p| p < 4) {
            return Err("each reduced Gaussian row must contain >= 4 points".to_string());
        }
        if !(rsphere > 0.0) || !rsphere.is_finite() {
            return Err(format!("rsphere must be positive, got {rsphere}"));
        }
        if legfunc != "stored" && legfunc != "computed" {
            return Err(format!(
                "legfunc must be 'stored' or 'computed', got '{legfunc}'"
            ));
        }

        // Ring-pair bookkeeping, as in the Fortran `pair_count = nlat / 2` and the loop that clears
        // `symmetric_pl` when `pl(j) /= pl(nlat - j + 1)`.
        let nlat = pl.len();
        if nlat > MAX_REDUCED_NLAT {
            return Err(format!(
                "pl must contain at most {MAX_REDUCED_NLAT} rows, got {nlat}"
            ));
        }
        let offsets_cap = nlat
            .checked_add(1)
            .ok_or_else(|| format!("pl length is too large: {nlat}"))?;
        let pair_count = nlat / 2;
        let symmetric_pl = (0..pair_count).all(|j| pl[j] == pl[nlat - 1 - j]);
        let is_nh_monotonic = (1..pair_count).all(|j| pl[j] >= pl[j - 1]);

        // Packed-buffer offsets, same values as the Fortran `offsets(1) = 0; offsets(j + 1) = total`.
        let max_npoints = max_reduced_npoints();
        let mut offsets = try_vec_with_capacity(offsets_cap)?;
        offsets.push(0);
        let mut total = 0usize;
        for &p in &pl {
            total = total
                .checked_add(p)
                .ok_or_else(|| "total reduced Gaussian grid points overflow usize".to_string())?;
            if total > max_npoints {
                return Err(format!(
                    "total reduced Gaussian grid points ({total}) exceeds maximum allowed ({max_npoints})"
                ));
            }
            offsets.push(total);
        }

        // Offsets for a south-to-north packed buffer (rings visited in reverse order).
        // No direct Fortran counterpart.
        let mut s2n_offsets = try_vec_with_capacity(offsets_cap)?;
        s2n_offsets.push(0);
        let mut s2n_total = 0usize;
        for &p in pl.iter().rev() {
            s2n_total = s2n_total
                .checked_add(p)
                .ok_or_else(|| "total reduced Gaussian grid points overflow usize".to_string())?;
            if s2n_total > max_npoints {
                return Err(format!(
                    "total reduced Gaussian grid points ({s2n_total}) exceeds maximum allowed ({max_npoints})"
                ));
            }
            s2n_offsets.push(s2n_total);
        }

        let first_pair_full = if symmetric_pl && is_nh_monotonic {
            let mut fp = try_vec_with_capacity(nlat)?;
            for m in 0..nlat {
                let twom = m
                    .checked_mul(2)
                    .ok_or_else(|| format!("nlat is too large: {nlat}"))?;
                let mut j = 0usize;
                while j < pair_count && twom > pl[j] {
                    j += 1;
                }
                fp.push(j);
            }
            fp
        } else {
            try_vec_filled(0, nlat)?
        };

        Ok(Self {
            pl,
            offsets,
            s2n_offsets,
            nlat,
            npoints: total,
            rsphere,
            legfunc,
            symmetric_pl,
            is_nh_monotonic,
            first_pair_full,
            basis_f32: OnceLock::new(),
            basis_f64: OnceLock::new(),
            plans_f32: OnceLock::new(),
            plans_f64: OnceLock::new(),
            fft_f32: FftCache::new(),
            fft_f64: FftCache::new(),
            scratch: PrecisionScratchPools::new(),
        })
    }

    /// Cached per-row real-FFT plans for precision `T`.
    #[inline]
    fn row_plans<T: TypedReducedBasis>(&self) -> &ReducedRowPlans<T> {
        T::get_row_plans(self)
    }

    /// Precomputed `first_pair[..mmax]` slice (`0` when non-symmetric/non-monotonic).
    #[inline]
    fn first_pair_slice(&self, mmax: usize) -> &[usize] {
        &self.first_pair_full[..mmax]
    }

    /// Safely partition a packed field of `npoints` values into per-ring-pair mutable slices
    /// `(row_n, row_s)` plus an optional equatorial slice `row_eq` (respecting `south_to_north`).
    fn split_field_pairs<'a, T>(
        &self,
        field: &'a mut [T],
        south_to_north: bool,
    ) -> (Vec<(&'a mut [T], &'a mut [T])>, Option<&'a mut [T]>) {
        let pair_count = self.nlat / 2;
        let imid = (self.nlat + 1) / 2;
        let is_odd = self.nlat % 2 == 1;
        let half_len = if !south_to_north {
            self.offsets[pair_count]
        } else {
            self.s2n_offsets[pair_count]
        };
        let (first_half, rest) = field.split_at_mut(half_len);
        let eq_len = if is_odd { self.pl[imid - 1] } else { 0 };
        let (eq_slice, second_half) = rest.split_at_mut(eq_len);

        let mut pairs = Vec::with_capacity(pair_count);
        let mut f_rem = first_half;
        let mut s_rem = second_half;
        for j in 0..pair_count {
            let row_nlon = self.pl[j];
            let (f_head, f_tail) = f_rem.split_at_mut(row_nlon);
            f_rem = f_tail;
            let split_at = s_rem.len() - row_nlon;
            let (s_head, s_tail) = s_rem.split_at_mut(split_at);
            s_rem = s_head;
            if !south_to_north {
                pairs.push((f_head, s_tail));
            } else {
                pairs.push((s_tail, f_head));
            }
        }
        (pairs, if is_odd { Some(eq_slice) } else { None })
    }

    /// Legendre row basis for precision `T` (Gaussian weights, sin(theta) and the parity-split
    /// P and dP/dtheta tables), built on first use.
    ///
    /// No direct Fortran counterpart; the Fortran passes `weights`, `basis`, `dbasis` and
    /// `sin_theta` as arguments (see reduced_gaussian_legendre_basis and
    /// reduced_gaussian_legendre_derivative_basis).
    #[inline]
    fn basis<T: TypedReducedBasis>(&self) -> Result<&ReducedRowBasis<T>, String> {
        T::get_basis(self)
    }

    /// Start offset and length of ring `j_n2s` inside a packed field.
    ///
    /// - `j_n2s`: ring index counted north to south (0 = northernmost).
    /// - `south_to_north`: when false the buffer is stored north to south and the offset is
    ///   `offsets[j_n2s]`; when true the buffer is stored south to north and the ring starts at
    ///   `s2n_offsets[nlat - 1 - j_n2s]`.
    ///
    /// Returns `(offset, pl[j_n2s])`. No direct Fortran counterpart (the Fortran always reads
    /// `offsets(j)` of a north-to-south buffer).
    #[inline]
    fn row_range(&self, j_n2s: usize, south_to_north: bool) -> (usize, usize) {
        if !south_to_north {
            (self.offsets[j_n2s], self.pl[j_n2s])
        } else {
            let s_idx = self.nlat - 1 - j_n2s;
            (self.s2n_offsets[s_idx], self.pl[j_n2s])
        }
    }

    /// Grid to spectral transform of scalar fields on a packed reduced Gaussian grid.
    ///
    /// For every field and every ring a real FFT of length `pl[j]` is taken and the Fourier
    /// coefficients with `m <= min(ntrunc, pl[j] / 2)` are kept. The Legendre analysis for each
    /// wavenumber `m` then sums over rings with Gaussian weights:
    ///
    /// ```text
    /// a_n^m = sum_j (w_j / pl[j]) * c_m(j) * P_n^m(cos theta_j)
    /// ```
    ///
    /// where `c_m(j)` is the complex Fourier coefficient of ring `j` and a ring with
    /// `2 * m > pl[j]` does not contribute to wavenumber `m`.
    ///
    /// # Arguments
    /// - `grid`: input values, shape `(nt, npoints)` in C order, rings packed north to south
    ///   (or south to north if `south_to_north`), longitudes in increasing order inside each ring.
    /// - `out_spec`: output complex coefficients, at least `nt * nmdim` elements laid out as
    ///   `(nt, nmdim)` with `nmdim = (ntrunc + 1) * (ntrunc + 2) / 2`; index `spectral_offset(m, ntrunc) + (n - m)`.
    ///   It is zeroed first and fully overwritten.
    /// - `ntrunc`: triangular truncation, `0 <= ntrunc <= nlat - 1`.
    /// - `south_to_north`: ring order of the packed buffer, see `row_range`.
    ///
    /// # Errors
    /// - `Err` if `ntrunc >= nlat` (Fortran `ierror = 2`), raised by the basis builder.
    /// - `nt == 0` returns `Ok(())` without touching the output (Fortran `ierror = 3`, `nt < 1`).
    /// - `out_spec` shorter than `nt * nmdim` or a grid with fewer than `npoints` columns panics
    ///   (Fortran `ierror = 4`, `total /= ngptot`).
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_grdtospec
    ///
    /// Difference from Fortran: the Fortran loops over all rings and fields with one `hrfftf` per
    /// ring and accumulates `weights(j) * basis(j, nm)` in double precision. Here, for symmetric
    /// `pl`, the north/south ring pairs are folded into sum (`n - m` even) and difference
    /// (`n - m` odd) parts and each wavenumber is reduced with one GEMM per parity; non-symmetric
    /// `pl` uses a direct per-ring loop (the Fortran algorithm). The `1 / pl[j]` scaling is
    /// applied to the ring values before the FFT instead of to the FFT output.
    pub fn grdtospec<T: TypedReducedBasis>(
        &self,
        grid: &ndarray::ArrayView2<'_, T>,
        out_spec: &mut [Complex<T>],
        ntrunc: usize,
        south_to_north: bool,
    ) -> Result<(), String> {
        // Fortran validation order: nlat < 3 (1), ntrunc range (2), nt < 1 (3); see the `# Errors` section.
        let nt = grid.shape()[0];
        let nmdim = nmdim_from_ntrunc(ntrunc);
        if nt == 0 {
            return Ok(());
        }

        // Gaussian weights, parity-split Legendre tables and the ring-pair counts
        // (`imid`, `imm1`, `pair_count`) for this `ntrunc`.
        let rb = self.basis::<T>()?;
        let basis_data = rb.ensure_basis(ntrunc)?;
        let imid = rb.imid;
        let imm1 = rb.imm1;
        let pair_count = rb.pair_count;
        let is_odd_nlat = self.nlat % 2 == 1;
        let mmax = ntrunc + 1;
        let first_pair = self.first_pair_slice(mmax);
        let row_plans = self.row_plans::<T>();
        let plans = &row_plans.plans;
        let max_r2c_scratch = row_plans.max_r2c_scratch;

        let contiguous = grid.as_slice();
        let nthreads = active_threads();

        // Symmetric `pl`: fold ring pair (j, nlat - 1 - j) into even and odd parts, FFT each part,
        // then Legendre-analyse each parity with one product per wavenumber `m`.
        if self.symmetric_pl {
            // Fields are processed in tiles of `max_tile` to bound scratch memory.
            let per_field_bytes =
                scalar_analysis_per_field_bytes(mmax, imid, imm1, nmdim, T::BYTES);
            let max_tile =
                compute_tile_size_with_budget(per_field_bytes, nt, analysis_scratch_budget_bytes());
            let max_cols = 2 * max_tile;
            let max_fe_stride = padded_stride(imid * max_cols);
            let max_fo_stride = padded_stride(imm1 * max_cols);
            let max_rows = basis_data.p_even.rows_for_m(0, ntrunc).max(1);
            let mut ws = self.scratch.checkout::<T>();
            let (f_even, f_odd, spec_tri, fft_e_ki, fft_o_ki) = ws.scalar_analysis(
                mmax * max_fe_stride,
                mmax * max_fo_stride,
                nmdim * max_cols,
                max_tile * imid * mmax,
                max_tile * imm1 * mmax,
            );

            let mut start = 0usize;
            while start < nt {
                let tile = (nt - start).min(max_tile);
                let cols = 2 * tile;
                let fe_m_stride = padded_stride(imid * cols);
                let fo_m_stride = padded_stride(imm1 * cols);
                let work_elems = tile * self.npoints;
                let par_m = mmax * imid * cols >= PAR_WORK_THRESHOLD;

                let init_r2c = || {
                    (
                        vec![T::ZERO; rb.max_nlon],
                        vec![T::ZERO; rb.max_nlon],
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); max_r2c_scratch],
                    )
                };

                let fold_pair = |k: usize,
                                 j: usize,
                                 real_e: &mut [T],
                                 real_o: &mut [T],
                                 cpx_buf: &mut [Complex<T>],
                                 scratch: &mut [Complex<T>],
                                 fe_row: &mut [Complex<T>],
                                 fo_row: &mut [Complex<T>]| {
                    let row_nlon = self.pl[j];
                    let (off_n, _) = self.row_range(j, south_to_north);
                    let (off_s, _) = self.row_range(self.nlat - 1 - j, south_to_north);
                    let scale = T::from_real(rb.weights_f64[j] / (row_nlon as f64));
                    if let Some(sl) = contiguous {
                        let row_n =
                            &sl[k * self.npoints + off_n..k * self.npoints + off_n + row_nlon];
                        let row_s =
                            &sl[k * self.npoints + off_s..k * self.npoints + off_s + row_nlon];
                        for i in 0..row_nlon {
                            let vn = row_n[i];
                            let vs = row_s[i];
                            real_e[i] = (vn + vs) * scale;
                            real_o[i] = (vn - vs) * scale;
                        }
                    } else {
                        for i in 0..row_nlon {
                            let vn = grid[[k, off_n + i]];
                            let vs = grid[[k, off_s + i]];
                            real_e[i] = (vn + vs) * scale;
                            real_o[i] = (vn - vs) * scale;
                        }
                    }
                    let nfreq = row_nlon / 2 + 1;
                    let mlimit = ntrunc.min(row_nlon / 2);
                    let r2c = &plans[j].r2c;
                    let slen = r2c.get_scratch_len();
                    run_r2c(
                        r2c.as_ref(),
                        &mut real_e[..row_nlon],
                        &mut cpx_buf[..nfreq],
                        &mut scratch[..slen],
                        "reduced r2c even failed",
                    )?;
                    fe_row[..mlimit + 1].copy_from_slice(&cpx_buf[..mlimit + 1]);
                    if mlimit + 1 < mmax {
                        fe_row[mlimit + 1..].fill(T::complex_zero());
                    }

                    run_r2c(
                        r2c.as_ref(),
                        &mut real_o[..row_nlon],
                        &mut cpx_buf[..nfreq],
                        &mut scratch[..slen],
                        "reduced r2c odd failed",
                    )?;
                    fo_row[..mlimit + 1].copy_from_slice(&cpx_buf[..mlimit + 1]);
                    if mlimit + 1 < mmax {
                        fo_row[mlimit + 1..].fill(T::complex_zero());
                    }
                    Ok::<(), String>(())
                };

                let fold_eq = |k: usize,
                               real_e: &mut [T],
                               cpx_buf: &mut [Complex<T>],
                               scratch: &mut [Complex<T>],
                               fe_k: &mut [Complex<T>]| {
                    let j = imid - 1;
                    let row_nlon = self.pl[j];
                    let (off_eq, _) = self.row_range(j, south_to_north);
                    let scale = T::from_real(rb.weights_f64[j] / (row_nlon as f64));
                    if let Some(sl) = contiguous {
                        let row_eq =
                            &sl[k * self.npoints + off_eq..k * self.npoints + off_eq + row_nlon];
                        for i in 0..row_nlon {
                            real_e[i] = row_eq[i] * scale;
                        }
                    } else {
                        for i in 0..row_nlon {
                            real_e[i] = grid[[k, off_eq + i]] * scale;
                        }
                    }
                    let nfreq = row_nlon / 2 + 1;
                    let mlimit = ntrunc.min(row_nlon / 2);
                    let r2c = &plans[j].r2c;
                    let slen = r2c.get_scratch_len();
                    run_r2c(
                        r2c.as_ref(),
                        &mut real_e[..row_nlon],
                        &mut cpx_buf[..nfreq],
                        &mut scratch[..slen],
                        "reduced r2c eq failed",
                    )?;
                    let fe_row = &mut fe_k[j * mmax..(j + 1) * mmax];
                    fe_row[..mlimit + 1].copy_from_slice(&cpx_buf[..mlimit + 1]);
                    if mlimit + 1 < mmax {
                        fe_row[mlimit + 1..].fill(T::complex_zero());
                    }
                    Ok::<(), String>(())
                };

                // Step 1: Fold N/S ring pairs + r2c along lon
                if work_elems >= PAR_WORK_THRESHOLD {
                    if tile >= nthreads || tile >= 8 {
                        try_par_zip2_chunks_mut_init(
                            &mut fft_e_ki[..tile * imid * mmax],
                            imid * mmax,
                            &mut fft_o_ki[..tile * imm1 * mmax],
                            imm1 * mmax,
                            init_r2c,
                            |st, tk, fe_k, fo_k| {
                                let k = start + tk;
                                let (real_e, real_o, cpx_buf, scratch) = st;
                                for j in 0..pair_count {
                                    fold_pair(
                                        k,
                                        j,
                                        real_e,
                                        real_o,
                                        cpx_buf,
                                        scratch,
                                        &mut fe_k[j * mmax..(j + 1) * mmax],
                                        &mut fo_k[j * mmax..(j + 1) * mmax],
                                    )?;
                                }
                                if is_odd_nlat {
                                    fold_eq(k, real_e, cpx_buf, scratch, fe_k)?;
                                }
                                Ok(())
                            },
                        )?;
                    } else {
                        for tk in 0..tile {
                            let k = start + tk;
                            let fe_k = &mut fft_e_ki[tk * imid * mmax..(tk + 1) * imid * mmax];
                            let fo_k = &mut fft_o_ki[tk * imm1 * mmax..(tk + 1) * imm1 * mmax];
                            try_par_zip2_chunks_mut_init(
                                &mut fe_k[..pair_count * mmax],
                                mmax,
                                &mut fo_k[..pair_count * mmax],
                                mmax,
                                init_r2c,
                                |st, j, fe_row, fo_row| {
                                    let (real_e, real_o, cpx_buf, scratch) = st;
                                    fold_pair(
                                        k, j, real_e, real_o, cpx_buf, scratch, fe_row, fo_row,
                                    )
                                },
                            )?;
                            if is_odd_nlat {
                                let (mut real_e, _, mut cpx_buf, mut scratch) = init_r2c();
                                fold_eq(k, &mut real_e, &mut cpx_buf, &mut scratch, fe_k)?;
                            }
                        }
                    }
                } else {
                    let (mut real_e, mut real_o, mut cpx_buf, mut scratch) = init_r2c();
                    for tk in 0..tile {
                        let k = start + tk;
                        let fe_k = &mut fft_e_ki[tk * imid * mmax..(tk + 1) * imid * mmax];
                        let fo_k = &mut fft_o_ki[tk * imm1 * mmax..(tk + 1) * imm1 * mmax];
                        for j in 0..pair_count {
                            fold_pair(
                                k,
                                j,
                                &mut real_e,
                                &mut real_o,
                                &mut cpx_buf,
                                &mut scratch,
                                &mut fe_k[j * mmax..(j + 1) * mmax],
                                &mut fo_k[j * mmax..(j + 1) * mmax],
                            )?;
                        }
                        if is_odd_nlat {
                            fold_eq(k, &mut real_e, &mut cpx_buf, &mut scratch, fe_k)?;
                        }
                    }
                }

                // Step 2: Strip pack (strips of 8 wavenumbers) into f_even / f_odd with padded strides
                let pack_strip =
                    |(strip_idx, (fe_strip, fo_strip)): (usize, (&mut [T], &mut [T]))| {
                        let m0 = strip_idx * 8;
                        let m_cnt = fe_strip.len() / fe_m_stride;
                        for i in 0..imid {
                            for tk in 0..tile {
                                let src_base = (tk * imid + i) * mmax + m0;
                                for dm in 0..m_cnt {
                                    let c = fft_e_ki[src_base + dm];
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
                                    let c = fft_o_ki[src_base + dm];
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

                // Step 3: Single merged Rayon pass for even + odd Legendre GEMMs into compact triangular spec_tri
                {
                    let mut tri_blocks =
                        split_triangular_mut(&mut spec_tri[..nmdim * cols], mmax, ntrunc, cols);
                    let run_gemm_m = |tmp: &mut Vec<T>, (m, tri_m): &mut (usize, &mut [T])| {
                        let m = *m;
                        let ne = basis_data.p_even.rows_for_m(m, ntrunc);
                        if ne > 0 {
                            let j0 = first_pair[m].min(imid);
                            let p_blk = basis_data.p_even.block_for_m(m, ntrunc);
                            let fe_m = &f_even[m * fe_m_stride..m * fe_m_stride + imid * cols];
                            T::faer_gemm_subcols(
                                tmp,
                                ne,
                                cols,
                                Accum::Replace,
                                p_blk,
                                imid,
                                fe_m,
                                j0,
                            );
                            for r in 0..ne {
                                tri_m[(2 * r) * cols..(2 * r + 1) * cols]
                                    .copy_from_slice(&tmp[r * cols..(r + 1) * cols]);
                            }
                        }
                        let no = basis_data.p_odd.rows_for_m(m, ntrunc);
                        if no > 0 {
                            let j0 = first_pair[m].min(imm1);
                            let p_blk = basis_data.p_odd.block_for_m(m, ntrunc);
                            let fo_m = &f_odd[m * fo_m_stride..m * fo_m_stride + imm1 * cols];
                            T::faer_gemm_subcols(
                                tmp,
                                no,
                                cols,
                                Accum::Replace,
                                p_blk,
                                imm1,
                                fo_m,
                                j0,
                            );
                            for r in 0..no {
                                tri_m[(2 * r + 1) * cols..(2 * r + 2) * cols]
                                    .copy_from_slice(&tmp[r * cols..(r + 1) * cols]);
                            }
                        }
                    };
                    if par_m {
                        par_slice_mut_init(
                            &mut tri_blocks,
                            1,
                            || vec![T::ZERO; max_rows * cols],
                            |tmp, _idx, blk| run_gemm_m(tmp, blk),
                        );
                    } else {
                        let mut tmp = vec![T::ZERO; max_rows * cols];
                        for blk in &mut tri_blocks {
                            run_gemm_m(&mut tmp, blk);
                        }
                    }
                }

                // Step 4: Sequential contiguous scatter per field (parallel across tile)
                let scatter_field = |(tk, out_row): (usize, &mut [Complex<T>])| {
                    for nm in 0..nmdim {
                        let idx = nm * cols + 2 * tk;
                        out_row[nm] = Complex::new(spec_tri[idx], spec_tri[idx + 1]);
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
        } else {
            // Non-symmetric pl fallback
            let full_plans = plans;
            let nlat = self.nlat;
            try_par_chunks_mut_init(
                &mut out_spec[..nt * nmdim],
                nmdim,
                || (),
                |(), k, out_row| -> Result<(), String> {
                    out_row.fill(T::complex_zero());
                    let mut real_row = vec![T::ZERO; rb.max_nlon];
                    let mut cpx_buf = vec![T::complex_zero(); rb.max_nlon / 2 + 1];
                    let mut scratch = vec![T::complex_zero(); max_r2c_scratch];
                    let mut fft_rows = vec![T::complex_zero(); nlat * mmax];

                    for j in 0..nlat {
                        let row_nlon = self.pl[j];
                        let (off, _) = self.row_range(j, south_to_north);
                        let inv_nlon = T::from_real(1.0 / (row_nlon as f64));
                        if let Some(sl) = contiguous {
                            let row =
                                &sl[k * self.npoints + off..k * self.npoints + off + row_nlon];
                            for i in 0..row_nlon {
                                real_row[i] = row[i] * inv_nlon;
                            }
                        } else {
                            for i in 0..row_nlon {
                                real_row[i] = grid[[k, off + i]] * inv_nlon;
                            }
                        }
                        let nfreq = row_nlon / 2 + 1;
                        let mlimit = ntrunc.min(row_nlon / 2);
                        let r2c = &full_plans[j].r2c;
                        let slen = r2c.get_scratch_len();
                        run_r2c(
                            r2c.as_ref(),
                            &mut real_row[..row_nlon],
                            &mut cpx_buf[..nfreq],
                            &mut scratch[..slen],
                            "reduced r2c asym failed",
                        )?;
                        fft_rows[j * mmax..j * mmax + mlimit + 1]
                            .copy_from_slice(&cpx_buf[..mlimit + 1]);
                    }

                    for m in 0..mmax {
                        let m_base = spectral_offset(m, ntrunc);
                        let ne = basis_data.p_even.rows_for_m(m, ntrunc);
                        let no = basis_data.p_odd.rows_for_m(m, ntrunc);
                        let pe = basis_data.p_even.block_for_m(m, ntrunc);
                        let po = basis_data.p_odd.block_for_m(m, ntrunc);
                        for j in 0..nlat {
                            if 2 * m > self.pl[j] {
                                continue;
                            }
                            let c = fft_rows[j * mmax + m];
                            let w = rb.weights_f64[j];
                            let is_south = j >= imid;
                            let j_nh = if is_south { nlat - 1 - j } else { j };
                            let w_re = w * c.re.to_f64();
                            let w_im = w * c.im.to_f64();
                            for r in 0..ne {
                                let p = pe[r * imid + j_nh].to_f64();
                                let nm = m_base + 2 * r;
                                out_row[nm] = out_row[nm]
                                    + Complex::new(T::from_real(w_re * p), T::from_real(w_im * p));
                            }
                            if j_nh < imm1 {
                                for r in 0..no {
                                    let p = po[r * imm1 + j_nh].to_f64();
                                    let s = if is_south { -p } else { p };
                                    let nm = m_base + 1 + 2 * r;
                                    out_row[nm] = out_row[nm]
                                        + Complex::new(
                                            T::from_real(w_re * s),
                                            T::from_real(w_im * s),
                                        );
                                }
                            }
                        }
                    }
                    Ok(())
                },
            )?;
        }

        Ok(())
    }

    /// Spectral to grid transform of scalar fields onto a packed reduced Gaussian grid.
    ///
    /// For every ring `j` and wavenumber `m <= min(ntrunc, pl[j] / 2)` the ring Fourier
    /// coefficient is the Legendre sum over degrees,
    ///
    /// ```text
    /// c_m(j) = sum_{n = m}^{ntrunc} a_n^m * P_n^m(cos theta_j)
    /// ```
    ///
    /// and an inverse real FFT of length `pl[j]` gives the ring values.
    ///
    /// # Arguments
    /// - `spec`: complex coefficients, shape `(nt, nmdim)` in C order, `nmdim = (ntrunc + 1) * (ntrunc + 2) / 2`.
    /// - `out_grid`: output, at least `nt * npoints` elements laid out as `(nt, npoints)`, rings packed
    ///   north to south (or south to north if `south_to_north`); fully overwritten.
    /// - `ntrunc`: triangular truncation, `0 <= ntrunc <= nlat - 1`.
    /// - `south_to_north`: ring order of the packed buffer, see `row_range`.
    ///
    /// # Errors
    /// - `Err` if `ntrunc >= nlat` (Fortran `ierror = 2`).
    /// - `nt == 0` returns `Ok(())` (Fortran `ierror = 4`, `nt < 1`).
    /// - a spectral array whose second dimension differs from `nmdim` (Fortran `ierror = 3`) or an
    ///   output buffer that is too short (Fortran `ierror = 5`) is not reported as an error here;
    ///   it panics on out-of-range indexing.
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_spectogrd
    ///
    /// Difference from Fortran: implemented through `spectogrd_batch` (shared with
    /// `spectogrd_pair`); see that function for the per-parity products. The imaginary part of the
    /// `m = 0` coefficient is ignored, as in the Fortran, which never reads it.
    pub fn spectogrd<T: TypedReducedBasis>(
        &self,
        spec: &ndarray::ArrayView2<'_, Complex<T>>,
        out_grid: &mut [T],
        ntrunc: usize,
        south_to_north: bool,
    ) -> Result<(), String> {
        self.spectogrd_batch(spec, None, out_grid, None, ntrunc, south_to_north)
    }

    /// Spectral to grid transform of two scalar fields (a and b) in a single pass.
    ///
    /// Same algorithm and layout as `spectogrd`; the two batches share the Legendre products and
    /// the FFT loop (the two fields are stacked as extra columns).
    ///
    /// # Arguments
    /// - `spec_a`, `spec_b`: coefficients, each `(nt, nmdim)` in C order.
    /// - `out_a`, `out_b`: outputs, each at least `nt * npoints` elements, `(nt, npoints)` layout.
    /// - `ntrunc`, `south_to_north`: as in `spectogrd`.
    ///
    /// # Errors
    /// As `spectogrd`; `Err` if `ntrunc >= nlat`, and `Ok(())` for `nt == 0`.
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_spectogrd_pair
    pub fn spectogrd_pair<T: TypedReducedBasis>(
        &self,
        spec_a: &ndarray::ArrayView2<'_, Complex<T>>,
        spec_b: &ndarray::ArrayView2<'_, Complex<T>>,
        out_a: &mut [T],
        out_b: &mut [T],
        ntrunc: usize,
        south_to_north: bool,
    ) -> Result<(), String> {
        self.spectogrd_batch(
            spec_a,
            Some(spec_b),
            out_a,
            Some(out_b),
            ntrunc,
            south_to_north,
        )
    }

    /// Shared implementation of `spectogrd` and `spectogrd_pair`; `spec_b`/`out_b` are `None` for a
    /// single field.
    ///
    /// For symmetric `pl` each wavenumber `m` is synthesised separately for even and odd `n - m`:
    ///
    /// ```text
    /// f_even(j, m) = sum_{n - m even} a_n^m P_n^m(j)     (rings j in the northern half)
    /// f_odd(j, m)  = sum_{n - m odd}  a_n^m P_n^m(j)
    /// north ring j: f_even + f_odd,   south ring nlat - 1 - j: f_even - f_odd
    /// ```
    ///
    /// The ring coefficients are then inverse-transformed with a complex-to-real FFT of length
    /// `pl[j]`. The Fortran does the same with the two sums `scrm_real` / `scrm_real_s`
    /// (the south sum flips the sign of the odd-`n - m` terms).
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_spectogrd and reduced_gaussian_spectogrd_pair
    /// Difference from Fortran: rows are produced with `rustfft`/`realfft` `c2r` (no `2.0` and `0.5`
    /// factors, which only compensate `hrfftb` packing), and the pair case stacks field b after field a
    /// in the matrix columns (`idx = tile + tk`).
    fn spectogrd_batch<T: TypedReducedBasis>(
        &self,
        spec_a: &ndarray::ArrayView2<'_, Complex<T>>,
        spec_b: Option<&ndarray::ArrayView2<'_, Complex<T>>>,
        out_a: &mut [T],
        mut out_b: Option<&mut [T]>,
        ntrunc: usize,
        south_to_north: bool,
    ) -> Result<(), String> {
        let nt = spec_a.shape()[0];
        if nt == 0 {
            return Ok(());
        }
        let rb = self.basis::<T>()?;
        let basis_data = rb.ensure_basis(ntrunc)?;
        let imid = rb.imid;
        let imm1 = rb.imm1;
        let mmax = ntrunc + 1;
        let has_pair = spec_b.is_some();
        let nfields_per_k = if has_pair { 2 } else { 1 };

        let first_pair = self.first_pair_slice(mmax);
        let row_plans = self.row_plans::<T>();
        let plans = &row_plans.plans;
        let max_c2r_scratch = row_plans.max_c2r_scratch;
        let nthreads = active_threads();

        // Symmetric `pl` (Fortran `symmetric_pl` branch over `pair_count` ring pairs).
        if self.symmetric_pl {
            let per_field_bytes =
                scalar_synthesis_per_field_bytes(mmax, imid, imm1, nfields_per_k, T::BYTES);
            let max_tile = compute_tile_size_with_budget(
                per_field_bytes,
                nt,
                synthesis_scratch_budget_bytes(),
            );
            let max_cols = 2 * max_tile * nfields_per_k;
            let max_fe_stride = padded_stride(imid * max_cols);
            let max_fo_stride = padded_stride(imm1 * max_cols);

            let mut ws = self.scratch.checkout::<T>();
            let (f_even, f_odd) = ws.real_pair(mmax * max_fe_stride, mmax * max_fo_stride);
            let max_rows = basis_data.p_even.rows_for_m(0, ntrunc).max(1);

            let mut start = 0usize;
            while start < nt {
                let tile = (nt - start).min(max_tile);
                let eff_t = tile * nfields_per_k;
                let cols = 2 * eff_t;
                let fe_m_stride = padded_stride(imid * cols);
                let fo_m_stride = padded_stride(imm1 * cols);
                let work_elems = eff_t * self.npoints;
                let par_m = mmax * imid * cols >= PAR_WORK_THRESHOLD;

                // Single merged Rayon pass over m computes BOTH even and odd parity GEMMs with polar-ring skip.
                let do_syn_m =
                    |spec_m: &mut Vec<T>, (m, (fe_m, fo_m)): (usize, (&mut [T], &mut [T]))| {
                        let m_base = spectral_offset(m, ntrunc);
                        let j0_e = first_pair[m].min(imid);
                        let ne = basis_data.p_even.rows_for_m(m, ntrunc);
                        if ne == 0 || imid == 0 {
                            fe_m[..imid * cols].fill(T::ZERO);
                        } else {
                            for r in 0..ne {
                                let nm = m_base + 2 * r;
                                let dst = &mut spec_m[r * cols..(r + 1) * cols];
                                for tk in 0..tile {
                                    let ca = spec_a[[start + tk, nm]];
                                    dst[2 * tk] = ca.re;
                                    dst[2 * tk + 1] = if m == 0 { T::ZERO } else { ca.im };
                                    if let Some(sb) = spec_b {
                                        let cb = sb[[start + tk, nm]];
                                        let idx = tile + tk;
                                        dst[2 * idx] = cb.re;
                                        dst[2 * idx + 1] = if m == 0 { T::ZERO } else { cb.im };
                                    }
                                }
                            }
                            let p_blk = basis_data.p_even.block_for_m(m, ntrunc);
                            T::faer_gemm_subrows_t(
                                fe_m,
                                imid,
                                cols,
                                Accum::Replace,
                                p_blk,
                                ne,
                                spec_m,
                                j0_e,
                            );
                        }

                        let j0_o = first_pair[m].min(imm1);
                        let no = basis_data.p_odd.rows_for_m(m, ntrunc);
                        if no == 0 || imm1 == 0 {
                            fo_m[..imm1 * cols].fill(T::ZERO);
                        } else {
                            for r in 0..no {
                                let nm = m_base + 1 + 2 * r;
                                let dst = &mut spec_m[r * cols..(r + 1) * cols];
                                for tk in 0..tile {
                                    let ca = spec_a[[start + tk, nm]];
                                    dst[2 * tk] = ca.re;
                                    dst[2 * tk + 1] = if m == 0 { T::ZERO } else { ca.im };
                                    if let Some(sb) = spec_b {
                                        let cb = sb[[start + tk, nm]];
                                        let idx = tile + tk;
                                        dst[2 * idx] = cb.re;
                                        dst[2 * idx + 1] = if m == 0 { T::ZERO } else { cb.im };
                                    }
                                }
                            }
                            let p_blk = basis_data.p_odd.block_for_m(m, ntrunc);
                            T::faer_gemm_subrows_t(
                                fo_m,
                                imm1,
                                cols,
                                Accum::Replace,
                                p_blk,
                                no,
                                spec_m,
                                j0_o,
                            );
                        }
                    };
                if par_m {
                    par_zip2_chunks_mut_init(
                        &mut f_even[..mmax * fe_m_stride],
                        fe_m_stride,
                        &mut f_odd[..mmax * fo_m_stride],
                        fo_m_stride,
                        || vec![T::ZERO; max_rows * cols],
                        |spec_m, m, fe_m, fo_m| do_syn_m(spec_m, (m, (fe_m, fo_m))),
                    );
                } else {
                    let mut spec_m = vec![T::ZERO; max_rows * cols];
                    for (m, pair) in f_even[..mmax * fe_m_stride]
                        .chunks_mut(fe_m_stride)
                        .zip(f_odd[..mmax * fo_m_stride].chunks_mut(fo_m_stride))
                        .enumerate()
                    {
                        do_syn_m(&mut spec_m, (m, pair));
                    }
                }

                let init_syn_c2r = || {
                    (
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); max_c2r_scratch],
                    )
                };

                let synth_pair_row = |ek: usize,
                                      j: usize,
                                      cpx_n: &mut [Complex<T>],
                                      cpx_s: &mut [Complex<T>],
                                      scratch: &mut [Complex<T>],
                                      dst_n: &mut [T],
                                      dst_s: &mut [T]| {
                    let row_nlon = self.pl[j];
                    let nfreq = row_nlon / 2 + 1;
                    let mlimit = ntrunc.min(row_nlon / 2);
                    for m in 0..=mlimit {
                        let fe_idx = m * fe_m_stride + j * cols + 2 * ek;
                        let fo_idx = m * fo_m_stride + j * cols + 2 * ek;
                        let ge_re = f_even[fe_idx];
                        let ge_im = f_even[fe_idx + 1];
                        let go_re = f_odd[fo_idx];
                        let go_im = f_odd[fo_idx + 1];
                        cpx_n[m] = Complex::new(ge_re + go_re, ge_im + go_im);
                        cpx_s[m] = Complex::new(ge_re - go_re, ge_im - go_im);
                    }
                    if mlimit + 1 < nfreq {
                        cpx_n[mlimit + 1..nfreq].fill(T::complex_zero());
                        cpx_s[mlimit + 1..nfreq].fill(T::complex_zero());
                    }
                    cpx_n[0].im = T::ZERO;
                    cpx_s[0].im = T::ZERO;
                    if row_nlon % 2 == 0 {
                        cpx_n[row_nlon / 2].im = T::ZERO;
                        cpx_s[row_nlon / 2].im = T::ZERO;
                    }
                    let c2r = &plans[j].c2r;
                    let slen = c2r.get_scratch_len();
                    run_c2r(
                        c2r.as_ref(),
                        &mut cpx_n[..nfreq],
                        dst_n,
                        &mut scratch[..slen],
                        "reduced c2r north failed",
                    )?;
                    run_c2r(
                        c2r.as_ref(),
                        &mut cpx_s[..nfreq],
                        dst_s,
                        &mut scratch[..slen],
                        "reduced c2r south failed",
                    )
                };

                let synth_eq_row = |ek: usize,
                                    cpx_n: &mut [Complex<T>],
                                    scratch: &mut [Complex<T>],
                                    dst_eq: &mut [T]|
                 -> Result<(), String> {
                    let j = imid - 1;
                    let row_nlon = self.pl[j];
                    let nfreq = row_nlon / 2 + 1;
                    let mlimit = ntrunc.min(row_nlon / 2);
                    for m in 0..=mlimit {
                        let fe_idx = m * fe_m_stride + j * cols + 2 * ek;
                        cpx_n[m] = Complex::new(f_even[fe_idx], f_even[fe_idx + 1]);
                    }
                    if mlimit + 1 < nfreq {
                        cpx_n[mlimit + 1..nfreq].fill(T::complex_zero());
                    }
                    cpx_n[0].im = T::ZERO;
                    if row_nlon % 2 == 0 {
                        cpx_n[row_nlon / 2].im = T::ZERO;
                    }
                    let c2r = &plans[j].c2r;
                    let slen = c2r.get_scratch_len();
                    run_c2r(
                        c2r.as_ref(),
                        &mut cpx_n[..nfreq],
                        dst_eq,
                        &mut scratch[..slen],
                        "reduced c2r eq failed",
                    )
                };

                let run_field_seq =
                    |ek: usize,
                     st: &mut (Vec<Complex<T>>, Vec<Complex<T>>, Vec<Complex<T>>),
                     field_out: &mut [T]|
                     -> Result<(), String> {
                        let (cpx_n, cpx_s, scratch) = st;
                        let (mut pairs, eq_opt) = self.split_field_pairs(field_out, south_to_north);
                        for (j, (dst_n, dst_s)) in pairs.iter_mut().enumerate() {
                            synth_pair_row(ek, j, cpx_n, cpx_s, scratch, dst_n, dst_s)?;
                        }
                        if let Some(dst_eq) = eq_opt {
                            synth_eq_row(ek, cpx_n, scratch, dst_eq)?;
                        }
                        Ok(())
                    };

                let out_a_tile = &mut out_a[start * self.npoints..(start + tile) * self.npoints];
                let out_b_tile = out_b
                    .as_deref_mut()
                    .map(|sl| &mut sl[start * self.npoints..(start + tile) * self.npoints]);

                if work_elems >= PAR_WORK_THRESHOLD {
                    if eff_t >= nthreads || eff_t >= 8 {
                        if let Some(ob_tile) = out_b_tile {
                            let mut fields: Vec<&mut [T]> = out_a_tile
                                .chunks_mut(self.npoints)
                                .chain(ob_tile.chunks_mut(self.npoints))
                                .collect();
                            try_par_slice_mut_init(
                                &mut fields,
                                1,
                                init_syn_c2r,
                                |st, ek, field_out| run_field_seq(ek, st, field_out),
                            )?;
                        } else {
                            try_par_chunks_mut_init(
                                out_a_tile,
                                self.npoints,
                                init_syn_c2r,
                                |st, ek, field_out| run_field_seq(ek, st, field_out),
                            )?;
                        }
                    } else {
                        let run_one_par_rows =
                            |ek: usize, field_out: &mut [T]| -> Result<(), String> {
                                let (mut pairs, eq_opt) =
                                    self.split_field_pairs(field_out, south_to_north);
                                try_par_slice_mut_init(
                                    &mut pairs,
                                    1,
                                    init_syn_c2r,
                                    |st, j, (dst_n, dst_s)| {
                                        let (cpx_n, cpx_s, scratch) = st;
                                        synth_pair_row(ek, j, cpx_n, cpx_s, scratch, dst_n, dst_s)
                                    },
                                )?;
                                if let Some(dst_eq) = eq_opt {
                                    let (mut cpx_n, _, mut scratch) = init_syn_c2r();
                                    synth_eq_row(ek, &mut cpx_n, &mut scratch, dst_eq)?;
                                }
                                Ok(())
                            };
                        for (tk, field_out) in out_a_tile.chunks_mut(self.npoints).enumerate() {
                            run_one_par_rows(tk, field_out)?;
                        }
                        if let Some(ob_tile) = out_b_tile {
                            for (tk, field_out) in ob_tile.chunks_mut(self.npoints).enumerate() {
                                run_one_par_rows(tile + tk, field_out)?;
                            }
                        }
                    }
                } else {
                    let mut st = init_syn_c2r();
                    for (tk, field_out) in out_a_tile.chunks_mut(self.npoints).enumerate() {
                        run_field_seq(tk, &mut st, field_out)?;
                    }
                    if let Some(ob_tile) = out_b_tile {
                        for (tk, field_out) in ob_tile.chunks_mut(self.npoints).enumerate() {
                            run_field_seq(tile + tk, &mut st, field_out)?;
                        }
                    }
                }

                start += tile;
            }
        } else {
            // Non-symmetric pl fallback
            let full_plans = plans;
            let nlat = self.nlat;
            let synth_one =
                |spec: &ndarray::ArrayView2<'_, Complex<T>>, out: &mut [T]| -> Result<(), String> {
                    try_par_chunks_mut_init(
                        &mut out[..nt * self.npoints],
                        self.npoints,
                        || (),
                        |(), k, field_out| {
                            let mut cpx_buf = vec![T::complex_zero(); rb.max_nlon / 2 + 1];
                            let mut scratch = vec![T::complex_zero(); max_c2r_scratch];
                            for j in 0..nlat {
                                let row_nlon = self.pl[j];
                                let nfreq = row_nlon / 2 + 1;
                                let mlimit = ntrunc.min(row_nlon / 2);
                                cpx_buf[..nfreq].fill(T::complex_zero());
                                let is_south = j >= imid;
                                let j_nh = if is_south { nlat - 1 - j } else { j };
                                for m in 0..=mlimit {
                                    let m_base = spectral_offset(m, ntrunc);
                                    let ne = basis_data.p_even.rows_for_m(m, ntrunc);
                                    let no = basis_data.p_odd.rows_for_m(m, ntrunc);
                                    let pe = basis_data.p_even.block_for_m(m, ntrunc);
                                    let po = basis_data.p_odd.block_for_m(m, ntrunc);
                                    let mut sre = 0.0_f64;
                                    let mut sim = 0.0_f64;
                                    for r in 0..ne {
                                        let p = pe[r * imid + j_nh].to_f64();
                                        let c = spec[[k, m_base + 2 * r]];
                                        sre += c.re.to_f64() * p;
                                        sim += c.im.to_f64() * p;
                                    }
                                    if j_nh < imm1 {
                                        for r in 0..no {
                                            let p = po[r * imm1 + j_nh].to_f64();
                                            let s = if is_south { -p } else { p };
                                            let c = spec[[k, m_base + 1 + 2 * r]];
                                            sre += c.re.to_f64() * s;
                                            sim += c.im.to_f64() * s;
                                        }
                                    }
                                    cpx_buf[m] = Complex::new(T::from_real(sre), T::from_real(sim));
                                }
                                cpx_buf[0].im = T::ZERO;
                                if row_nlon % 2 == 0 {
                                    cpx_buf[row_nlon / 2].im = T::ZERO;
                                }
                                let c2r = &full_plans[j].c2r;
                                let slen = c2r.get_scratch_len();
                                let (off, _) = self.row_range(j, south_to_north);
                                run_c2r(
                                    c2r.as_ref(),
                                    &mut cpx_buf[..nfreq],
                                    &mut field_out[off..off + row_nlon],
                                    &mut scratch[..slen],
                                    "reduced c2r asym failed",
                                )?;
                            }
                            Ok::<(), String>(())
                        },
                    )
                };
            synth_one(spec_a, out_a)?;
            if let (Some(sb), Some(ob)) = (spec_b, out_b.as_deref_mut()) {
                synth_one(sb, ob)?;
            }
        }

        Ok(())
    }

    /// Vorticity and/or divergence spectra of a wind field given on a packed reduced Gaussian grid.
    ///
    /// For each field the wind components `u`, `v` are Fourier transformed ring by ring
    /// (`U_m(j)`, `V_m(j)` with the factor `1 / pl[j]`) and projected on the Legendre functions
    /// with Gaussian weights `w_j` and the sphere radius `R`:
    ///
    /// ```text
    /// div_n^m = sum_j (w_j / R) * [ i m P_n^m(j) / sin(theta_j) * U_m(j) + dP_n^m/dtheta(j) * V_m(j) ]
    /// vrt_n^m = sum_j (w_j / R) * [ i m P_n^m(j) / sin(theta_j) * V_m(j) - dP_n^m/dtheta(j) * U_m(j) ]
    /// ```
    ///
    /// Rings with `2 * m > pl[j]` do not contribute to wavenumber `m`.
    ///
    /// # Arguments
    /// - `ugrid`, `vgrid`: wind components, each `(nt, npoints)` in C order, rings packed north to south
    ///   (or south to north if `south_to_north`).
    /// - `out_vrt`, `out_div`: optional outputs, each at least `nt * nmdim` elements laid out as `(nt, nmdim)`;
    ///   a requested output is zeroed first and filled, `None` outputs are skipped.
    /// - `ntrunc`: triangular truncation, `0 <= ntrunc <= nlat - 1`.
    /// - `south_to_north`: ring order of the packed buffer, see `row_range`.
    /// - `mode`: `VrtDiv` (both), `VrtOnly` (vorticity) or `DivOnly` (divergence); selects which of
    ///   the two projections are computed.
    ///
    /// # Errors
    /// - `Err` if `ntrunc >= nlat` (Fortran `ierror = 2`).
    /// - `nt == 0` returns `Ok(())` (Fortran `ierror = 3`, `nt < 1`).
    /// - `rsphere <= 0` (Fortran `ierror = 4`) is rejected in `new`; `sin_theta <= 0` cannot occur for
    ///   Gaussian latitudes; `total /= ngptot` (Fortran `ierror = 5`) is not checked here.
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_getvrtdivspec (mode `VrtDiv`),
    /// reduced_gaussian_getvrtspec (`VrtOnly`) and reduced_gaussian_getdivspec (`DivOnly`), which
    /// call reduced_gaussian_getvecspec_component with `component = 1` (vorticity) or `2` (divergence).
    ///
    /// Difference from Fortran: one routine with a `VectorMode` instead of four Fortran entry points.
    /// `weight_inv_r[j] = w_j / R` and `weight_inv_r_sin[j] = w_j / (R sin(theta_j))` are folded into the
    /// right-hand sides before the products, as in the Fortran. For symmetric `pl` the ring pairs are folded
    /// into sum and difference parts (u and v each), because `P_n^m` is even or odd about the equator by
    /// the parity of `n - m` while `dP_n^m/dtheta` has the opposite parity.
    pub fn getvrtdivspec<T: TypedReducedBasis>(
        &self,
        ugrid: &ndarray::ArrayView2<'_, T>,
        vgrid: &ndarray::ArrayView2<'_, T>,
        mut out_vrt: Option<&mut [Complex<T>]>,
        mut out_div: Option<&mut [Complex<T>]>,
        ntrunc: usize,
        south_to_north: bool,
        mode: VectorMode,
    ) -> Result<(), String> {
        let nt = ugrid.shape()[0];
        let nmdim = nmdim_from_ntrunc(ntrunc);
        if nt == 0 {
            return Ok(());
        }
        if mode == VectorMode::VrtOnly {
            if let Some(ref mut d) = out_div {
                d[..nt * nmdim].fill(T::complex_zero());
            }
        } else if mode == VectorMode::DivOnly {
            if let Some(ref mut v) = out_vrt {
                v[..nt * nmdim].fill(T::complex_zero());
            }
        }

        let rb = self.basis::<T>()?;
        let basis_data = rb.ensure_dbasis(ntrunc)?;
        let dp_even = basis_data
            .dp_even
            .as_ref()
            .ok_or_else(|| "dp_even not initialized".to_string())?;
        let dp_odd = basis_data
            .dp_odd
            .as_ref()
            .ok_or_else(|| "dp_odd not initialized".to_string())?;
        let imid = rb.imid;
        let imm1 = rb.imm1;
        let pair_count = rb.pair_count;
        let is_odd_nlat = self.nlat % 2 == 1;
        let mmax = ntrunc + 1;
        let first_pair = self.first_pair_slice(mmax);

        let inv_r = 1.0 / self.rsphere;
        let weight_inv_r: Vec<f64> = rb.weights_f64.iter().map(|&w| w * inv_r).collect();
        let weight_inv_r_sin: Vec<f64> = weight_inv_r
            .iter()
            .zip(rb.sin_theta_f64.iter())
            .map(|(&wr, &s)| wr / s)
            .collect();

        let row_plans = self.row_plans::<T>();
        let plans = &row_plans.plans;
        let max_r2c_scratch = row_plans.max_r2c_scratch;

        let u_contig = ugrid.as_slice();
        let v_contig = vgrid.as_slice();
        let want_vrt = matches!(mode, VectorMode::VrtDiv | VectorMode::VrtOnly);
        let want_div = matches!(mode, VectorMode::VrtDiv | VectorMode::DivOnly);
        let nthreads = active_threads();

        if self.symmetric_pl {
            let col_mult = match mode {
                VectorMode::VrtDiv => 4,
                VectorMode::DivOnly | VectorMode::VrtOnly => 2,
            };
            let per_field_bytes =
                vector_analysis_per_field_bytes(mmax, imid, imm1, nmdim, col_mult, T::BYTES);
            let max_tile =
                compute_tile_size_with_budget(per_field_bytes, nt, analysis_scratch_budget_bytes());

            let max_cols = col_mult * max_tile;
            let max_imid_stride = padded_stride(imid * max_cols);
            let max_imm1_stride = padded_stride(imm1 * max_cols);
            let max_rows = basis_data.p_even.rows_for_m(0, ntrunc).max(1);

            let mut ws = self.scratch.checkout::<T>();
            let (
                rhs_pe,
                rhs_dpe,
                rhs_po,
                rhs_dpo,
                spec_tri,
                u_sum_ki,
                u_diff_ki,
                v_sum_ki,
                v_diff_ki,
            ) = ws.vector_analysis(
                mmax * max_imid_stride,
                mmax * max_imm1_stride,
                mmax * max_imm1_stride,
                mmax * max_imid_stride,
                nmdim * max_cols,
                max_tile * imid * mmax,
                max_tile * imm1 * mmax,
                max_tile * imid * mmax,
                max_tile * imm1 * mmax,
            );

            let mut start = 0usize;
            while start < nt {
                let tile = (nt - start).min(max_tile);
                let cols = col_mult * tile;
                let imid_stride = padded_stride(imid * cols);
                let imm1_stride = padded_stride(imm1 * cols);
                let work_elems = tile * self.npoints;
                let par_m = mmax * imid * cols >= PAR_WORK_THRESHOLD;

                let init_vec_r2c = || {
                    (
                        vec![T::ZERO; rb.max_nlon],
                        vec![T::ZERO; rb.max_nlon],
                        vec![T::ZERO; rb.max_nlon],
                        vec![T::ZERO; rb.max_nlon],
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); max_r2c_scratch],
                    )
                };

                let fold_vec_pair =
                    |k: usize,
                     j: usize,
                     r_us: &mut [T],
                     r_ud: &mut [T],
                     r_vs: &mut [T],
                     r_vd: &mut [T],
                     cpx_buf: &mut [Complex<T>],
                     scratch: &mut [Complex<T>],
                     us_row: &mut [Complex<T>],
                     ud_row: &mut [Complex<T>],
                     vs_row: &mut [Complex<T>],
                     vd_row: &mut [Complex<T>]| {
                        let row_nlon = self.pl[j];
                        let (off_n, _) = self.row_range(j, south_to_north);
                        let (off_s, _) = self.row_range(self.nlat - 1 - j, south_to_north);
                        let inv_nlon = T::from_real(1.0 / (row_nlon as f64));
                        if let (Some(usl), Some(vsl)) = (u_contig, v_contig) {
                            let un =
                                &usl[k * self.npoints + off_n..k * self.npoints + off_n + row_nlon];
                            let us =
                                &usl[k * self.npoints + off_s..k * self.npoints + off_s + row_nlon];
                            let vn =
                                &vsl[k * self.npoints + off_n..k * self.npoints + off_n + row_nlon];
                            let vs =
                                &vsl[k * self.npoints + off_s..k * self.npoints + off_s + row_nlon];
                            for i in 0..row_nlon {
                                r_us[i] = (un[i] + us[i]) * inv_nlon;
                                r_ud[i] = (un[i] - us[i]) * inv_nlon;
                                r_vs[i] = (vn[i] + vs[i]) * inv_nlon;
                                r_vd[i] = (vn[i] - vs[i]) * inv_nlon;
                            }
                        } else {
                            for i in 0..row_nlon {
                                let un = ugrid[[k, off_n + i]];
                                let us = ugrid[[k, off_s + i]];
                                let vn = vgrid[[k, off_n + i]];
                                let vs = vgrid[[k, off_s + i]];
                                r_us[i] = (un + us) * inv_nlon;
                                r_ud[i] = (un - us) * inv_nlon;
                                r_vs[i] = (vn + vs) * inv_nlon;
                                r_vd[i] = (vn - vs) * inv_nlon;
                            }
                        }
                        let nfreq = row_nlon / 2 + 1;
                        let mlimit = ntrunc.min(row_nlon / 2);
                        let r2c = &plans[j].r2c;
                        let slen = r2c.get_scratch_len();
                        run_r2c(
                            r2c.as_ref(),
                            &mut r_us[..row_nlon],
                            &mut cpx_buf[..nfreq],
                            &mut scratch[..slen],
                            "r2c us",
                        )?;
                        us_row[..mlimit + 1].copy_from_slice(&cpx_buf[..mlimit + 1]);
                        if mlimit + 1 < mmax {
                            us_row[mlimit + 1..].fill(T::complex_zero());
                        }
                        run_r2c(
                            r2c.as_ref(),
                            &mut r_ud[..row_nlon],
                            &mut cpx_buf[..nfreq],
                            &mut scratch[..slen],
                            "r2c ud",
                        )?;
                        ud_row[..mlimit + 1].copy_from_slice(&cpx_buf[..mlimit + 1]);
                        if mlimit + 1 < mmax {
                            ud_row[mlimit + 1..].fill(T::complex_zero());
                        }
                        run_r2c(
                            r2c.as_ref(),
                            &mut r_vs[..row_nlon],
                            &mut cpx_buf[..nfreq],
                            &mut scratch[..slen],
                            "r2c vs",
                        )?;
                        vs_row[..mlimit + 1].copy_from_slice(&cpx_buf[..mlimit + 1]);
                        if mlimit + 1 < mmax {
                            vs_row[mlimit + 1..].fill(T::complex_zero());
                        }
                        run_r2c(
                            r2c.as_ref(),
                            &mut r_vd[..row_nlon],
                            &mut cpx_buf[..nfreq],
                            &mut scratch[..slen],
                            "r2c vd",
                        )?;
                        vd_row[..mlimit + 1].copy_from_slice(&cpx_buf[..mlimit + 1]);
                        if mlimit + 1 < mmax {
                            vd_row[mlimit + 1..].fill(T::complex_zero());
                        }
                        Ok::<(), String>(())
                    };

                let fold_vec_eq = |k: usize,
                                   r_us: &mut [T],
                                   r_vs: &mut [T],
                                   cpx_buf: &mut [Complex<T>],
                                   scratch: &mut [Complex<T>],
                                   us_k: &mut [Complex<T>],
                                   vs_k: &mut [Complex<T>]| {
                    let j = imid - 1;
                    let row_nlon = self.pl[j];
                    let (off_eq, _) = self.row_range(j, south_to_north);
                    let inv_nlon = T::from_real(1.0 / (row_nlon as f64));
                    if let (Some(usl), Some(vsl)) = (u_contig, v_contig) {
                        let ueq =
                            &usl[k * self.npoints + off_eq..k * self.npoints + off_eq + row_nlon];
                        let veq =
                            &vsl[k * self.npoints + off_eq..k * self.npoints + off_eq + row_nlon];
                        for i in 0..row_nlon {
                            r_us[i] = ueq[i] * inv_nlon;
                            r_vs[i] = veq[i] * inv_nlon;
                        }
                    } else {
                        for i in 0..row_nlon {
                            r_us[i] = ugrid[[k, off_eq + i]] * inv_nlon;
                            r_vs[i] = vgrid[[k, off_eq + i]] * inv_nlon;
                        }
                    }
                    let nfreq = row_nlon / 2 + 1;
                    let mlimit = ntrunc.min(row_nlon / 2);
                    let r2c = &plans[j].r2c;
                    let slen = r2c.get_scratch_len();
                    run_r2c(
                        r2c.as_ref(),
                        &mut r_us[..row_nlon],
                        &mut cpx_buf[..nfreq],
                        &mut scratch[..slen],
                        "r2c ueq",
                    )?;
                    let us_row = &mut us_k[j * mmax..(j + 1) * mmax];
                    us_row[..mlimit + 1].copy_from_slice(&cpx_buf[..mlimit + 1]);
                    if mlimit + 1 < mmax {
                        us_row[mlimit + 1..].fill(T::complex_zero());
                    }
                    run_r2c(
                        r2c.as_ref(),
                        &mut r_vs[..row_nlon],
                        &mut cpx_buf[..nfreq],
                        &mut scratch[..slen],
                        "r2c veq",
                    )?;
                    let vs_row = &mut vs_k[j * mmax..(j + 1) * mmax];
                    vs_row[..mlimit + 1].copy_from_slice(&cpx_buf[..mlimit + 1]);
                    if mlimit + 1 < mmax {
                        vs_row[mlimit + 1..].fill(T::complex_zero());
                    }
                    Ok::<(), String>(())
                };

                // Step 1: fold N/S u,v and run r2c
                if work_elems >= PAR_WORK_THRESHOLD {
                    if tile >= nthreads || tile >= 8 {
                        try_par_zip4_chunks_mut_init(
                            &mut u_sum_ki[..tile * imid * mmax],
                            imid * mmax,
                            &mut u_diff_ki[..tile * imm1 * mmax],
                            imm1 * mmax,
                            &mut v_sum_ki[..tile * imid * mmax],
                            imid * mmax,
                            &mut v_diff_ki[..tile * imm1 * mmax],
                            imm1 * mmax,
                            init_vec_r2c,
                            |st, tk, us_k, ud_k, vs_k, vd_k| {
                                let k = start + tk;
                                let (r_us, r_ud, r_vs, r_vd, cpx_buf, scratch) = st;
                                for j in 0..pair_count {
                                    fold_vec_pair(
                                        k,
                                        j,
                                        r_us,
                                        r_ud,
                                        r_vs,
                                        r_vd,
                                        cpx_buf,
                                        scratch,
                                        &mut us_k[j * mmax..(j + 1) * mmax],
                                        &mut ud_k[j * mmax..(j + 1) * mmax],
                                        &mut vs_k[j * mmax..(j + 1) * mmax],
                                        &mut vd_k[j * mmax..(j + 1) * mmax],
                                    )?;
                                }
                                if is_odd_nlat {
                                    fold_vec_eq(k, r_us, r_vs, cpx_buf, scratch, us_k, vs_k)?;
                                }
                                Ok(())
                            },
                        )?;
                    } else {
                        for tk in 0..tile {
                            let k = start + tk;
                            let us_k = &mut u_sum_ki[tk * imid * mmax..(tk + 1) * imid * mmax];
                            let ud_k = &mut u_diff_ki[tk * imm1 * mmax..(tk + 1) * imm1 * mmax];
                            let vs_k = &mut v_sum_ki[tk * imid * mmax..(tk + 1) * imid * mmax];
                            let vd_k = &mut v_diff_ki[tk * imm1 * mmax..(tk + 1) * imm1 * mmax];
                            try_par_zip4_chunks_mut_init(
                                &mut us_k[..pair_count * mmax],
                                mmax,
                                &mut ud_k[..pair_count * mmax],
                                mmax,
                                &mut vs_k[..pair_count * mmax],
                                mmax,
                                &mut vd_k[..pair_count * mmax],
                                mmax,
                                init_vec_r2c,
                                |st, j, us_r, ud_r, vs_r, vd_r| {
                                    let (r_us, r_ud, r_vs, r_vd, cpx_buf, scratch) = st;
                                    fold_vec_pair(
                                        k, j, r_us, r_ud, r_vs, r_vd, cpx_buf, scratch, us_r, ud_r,
                                        vs_r, vd_r,
                                    )
                                },
                            )?;
                            if is_odd_nlat {
                                let (mut r_us, _, mut r_vs, _, mut cpx_buf, mut scratch) =
                                    init_vec_r2c();
                                fold_vec_eq(
                                    k,
                                    &mut r_us,
                                    &mut r_vs,
                                    &mut cpx_buf,
                                    &mut scratch,
                                    us_k,
                                    vs_k,
                                )?;
                            }
                        }
                    }
                } else {
                    let (mut r_us, mut r_ud, mut r_vs, mut r_vd, mut cpx_buf, mut scratch) =
                        init_vec_r2c();
                    for tk in 0..tile {
                        let k = start + tk;
                        let us_k = &mut u_sum_ki[tk * imid * mmax..(tk + 1) * imid * mmax];
                        let ud_k = &mut u_diff_ki[tk * imm1 * mmax..(tk + 1) * imm1 * mmax];
                        let vs_k = &mut v_sum_ki[tk * imid * mmax..(tk + 1) * imid * mmax];
                        let vd_k = &mut v_diff_ki[tk * imm1 * mmax..(tk + 1) * imm1 * mmax];
                        for j in 0..pair_count {
                            fold_vec_pair(
                                k,
                                j,
                                &mut r_us,
                                &mut r_ud,
                                &mut r_vs,
                                &mut r_vd,
                                &mut cpx_buf,
                                &mut scratch,
                                &mut us_k[j * mmax..(j + 1) * mmax],
                                &mut ud_k[j * mmax..(j + 1) * mmax],
                                &mut vs_k[j * mmax..(j + 1) * mmax],
                                &mut vd_k[j * mmax..(j + 1) * mmax],
                            )?;
                        }
                        if is_odd_nlat {
                            fold_vec_eq(
                                k,
                                &mut r_us,
                                &mut r_vs,
                                &mut cpx_buf,
                                &mut scratch,
                                us_k,
                                vs_k,
                            )?;
                        }
                    }
                }

                // Step 2: Strip pack (strips of 8 wavenumbers) with padded strides
                let pack_vec_strip = |(strip_idx, (((pe_s, dpe_s), po_s), dpo_s)): (
                    usize,
                    (((&mut [T], &mut [T]), &mut [T]), &mut [T]),
                )| {
                    let m0 = strip_idx * 8;
                    let m_cnt = pe_s.len() / imid_stride;
                    for j in 0..imid {
                        let wdp = T::from_real(weight_inv_r[j]);
                        let w_sin = weight_inv_r_sin[j];
                        for tk in 0..tile {
                            let base = (tk * imid + j) * mmax + m0;
                            for dm in 0..m_cnt {
                                let m = m0 + dm;
                                let wp = T::from_real((m as f64) * w_sin);
                                let us = u_sum_ki[base + dm];
                                let vs = v_sum_ki[base + dm];
                                let off = dm * imid_stride + j * cols;
                                match mode {
                                    VectorMode::VrtDiv => {
                                        pe_s[off + 4 * tk] = -wp * us.im;
                                        pe_s[off + 4 * tk + 1] = wp * us.re;
                                        pe_s[off + 4 * tk + 2] = -wp * vs.im;
                                        pe_s[off + 4 * tk + 3] = wp * vs.re;
                                        dpo_s[off + 4 * tk] = wdp * vs.re;
                                        dpo_s[off + 4 * tk + 1] = wdp * vs.im;
                                        dpo_s[off + 4 * tk + 2] = -wdp * us.re;
                                        dpo_s[off + 4 * tk + 3] = -wdp * us.im;
                                    }
                                    VectorMode::DivOnly => {
                                        pe_s[off + 2 * tk] = -wp * us.im;
                                        pe_s[off + 2 * tk + 1] = wp * us.re;
                                        dpo_s[off + 2 * tk] = wdp * vs.re;
                                        dpo_s[off + 2 * tk + 1] = wdp * vs.im;
                                    }
                                    VectorMode::VrtOnly => {
                                        pe_s[off + 2 * tk] = -wp * vs.im;
                                        pe_s[off + 2 * tk + 1] = wp * vs.re;
                                        dpo_s[off + 2 * tk] = -wdp * us.re;
                                        dpo_s[off + 2 * tk + 1] = -wdp * us.im;
                                    }
                                }
                            }
                        }
                    }
                    for j in 0..imm1 {
                        let wdp = T::from_real(weight_inv_r[j]);
                        let w_sin = weight_inv_r_sin[j];
                        for tk in 0..tile {
                            let base = (tk * imm1 + j) * mmax + m0;
                            for dm in 0..m_cnt {
                                let m = m0 + dm;
                                let wp = T::from_real((m as f64) * w_sin);
                                let ud = u_diff_ki[base + dm];
                                let vd = v_diff_ki[base + dm];
                                let off = dm * imm1_stride + j * cols;
                                match mode {
                                    VectorMode::VrtDiv => {
                                        dpe_s[off + 4 * tk] = wdp * vd.re;
                                        dpe_s[off + 4 * tk + 1] = wdp * vd.im;
                                        dpe_s[off + 4 * tk + 2] = -wdp * ud.re;
                                        dpe_s[off + 4 * tk + 3] = -wdp * ud.im;
                                        po_s[off + 4 * tk] = -wp * ud.im;
                                        po_s[off + 4 * tk + 1] = wp * ud.re;
                                        po_s[off + 4 * tk + 2] = -wp * vd.im;
                                        po_s[off + 4 * tk + 3] = wp * vd.re;
                                    }
                                    VectorMode::DivOnly => {
                                        dpe_s[off + 2 * tk] = wdp * vd.re;
                                        dpe_s[off + 2 * tk + 1] = wdp * vd.im;
                                        po_s[off + 2 * tk] = -wp * ud.im;
                                        po_s[off + 2 * tk + 1] = wp * ud.re;
                                    }
                                    VectorMode::VrtOnly => {
                                        dpe_s[off + 2 * tk] = -wdp * ud.re;
                                        dpe_s[off + 2 * tk + 1] = -wdp * ud.im;
                                        po_s[off + 2 * tk] = -wp * vd.im;
                                        po_s[off + 2 * tk + 1] = wp * vd.re;
                                    }
                                }
                            }
                        }
                    }
                };
                if par_m {
                    par_zip4_chunks_mut(
                        &mut rhs_pe[..mmax * imid_stride],
                        8 * imid_stride,
                        &mut rhs_dpe[..mmax * imm1_stride],
                        8 * imm1_stride,
                        &mut rhs_po[..mmax * imm1_stride],
                        8 * imm1_stride,
                        &mut rhs_dpo[..mmax * imid_stride],
                        8 * imid_stride,
                        |idx, a, b, c, d| pack_vec_strip((idx, (((a, b), c), d))),
                    );
                } else {
                    rhs_pe[..mmax * imid_stride]
                        .chunks_mut(8 * imid_stride)
                        .zip(rhs_dpe[..mmax * imm1_stride].chunks_mut(8 * imm1_stride))
                        .zip(rhs_po[..mmax * imm1_stride].chunks_mut(8 * imm1_stride))
                        .zip(rhs_dpo[..mmax * imid_stride].chunks_mut(8 * imid_stride))
                        .enumerate()
                        .for_each(pack_vec_strip);
                }

                // Step 3: Single merged Rayon pass for even + odd vector GEMMs into spec_tri
                {
                    let mut tri_blocks =
                        split_triangular_mut(&mut spec_tri[..nmdim * cols], mmax, ntrunc, cols);
                    let run_vec_m = |tmp: &mut Vec<T>, (m, tri_m): &mut (usize, &mut [T])| {
                        let m = *m;
                        let ne = basis_data.p_even.rows_for_m(m, ntrunc);
                        if ne > 0 {
                            let j0 = first_pair[m].min(imid);
                            if m > 0 {
                                let p_blk = basis_data.p_even.block_for_m(m, ntrunc);
                                let pe_m = &rhs_pe[m * imid_stride..m * imid_stride + imid * cols];
                                gemm_subcols(tmp, ne, cols, Accum::Replace, p_blk, imid, pe_m, j0);
                            } else {
                                tmp[..ne * cols].fill(T::ZERO);
                            }
                            if imm1 > 0 {
                                let j0_o = first_pair[m].min(imm1);
                                let dp_blk = dp_even.block_for_m(m, ntrunc);
                                let dpe_m =
                                    &rhs_dpe[m * imm1_stride..m * imm1_stride + imm1 * cols];
                                gemm_subcols(tmp, ne, cols, Accum::Add, dp_blk, imm1, dpe_m, j0_o);
                            }
                            for r in 0..ne {
                                let dst_row = &mut tri_m[(2 * r) * cols..(2 * r + 1) * cols];
                                dst_row.copy_from_slice(&tmp[r * cols..(r + 1) * cols]);
                                if m == 0 {
                                    for c in (1..cols).step_by(2) {
                                        dst_row[c] = T::ZERO;
                                    }
                                }
                            }
                        }

                        let no = basis_data.p_odd.rows_for_m(m, ntrunc);
                        if no > 0 {
                            let j0 = first_pair[m].min(imid);
                            let dp_blk = dp_odd.block_for_m(m, ntrunc);
                            let dpo_m = &rhs_dpo[m * imid_stride..m * imid_stride + imid * cols];
                            gemm_subcols(tmp, no, cols, Accum::Replace, dp_blk, imid, dpo_m, j0);
                            if m > 0 && imm1 > 0 {
                                let j0_o = first_pair[m].min(imm1);
                                let p_blk = basis_data.p_odd.block_for_m(m, ntrunc);
                                let po_m = &rhs_po[m * imm1_stride..m * imm1_stride + imm1 * cols];
                                gemm_subcols(tmp, no, cols, Accum::Add, p_blk, imm1, po_m, j0_o);
                            }
                            for r in 0..no {
                                let dst_row = &mut tri_m[(2 * r + 1) * cols..(2 * r + 2) * cols];
                                dst_row.copy_from_slice(&tmp[r * cols..(r + 1) * cols]);
                                if m == 0 {
                                    for c in (1..cols).step_by(2) {
                                        dst_row[c] = T::ZERO;
                                    }
                                }
                            }
                        }
                    };
                    if par_m {
                        par_slice_mut_init(
                            &mut tri_blocks,
                            1,
                            || vec![T::ZERO; max_rows * cols],
                            |tmp, _idx, blk| run_vec_m(tmp, blk),
                        );
                    } else {
                        let mut tmp = vec![T::ZERO; max_rows * cols];
                        for blk in &mut tri_blocks {
                            run_vec_m(&mut tmp, blk);
                        }
                    }
                }

                // Step 4: Sequential contiguous scatter per field (parallel across tile)
                let par_scatter = tile >= 2 && tile * nmdim >= PAR_WORK_THRESHOLD;
                match mode {
                    VectorMode::VrtDiv => {
                        if let (Some(div_all), Some(vrt_all)) =
                            (out_div.as_deref_mut(), out_vrt.as_deref_mut())
                        {
                            let d_tile = &mut div_all[start * nmdim..(start + tile) * nmdim];
                            let v_tile = &mut vrt_all[start * nmdim..(start + tile) * nmdim];
                            let scatter_both = |(tk, (d_row, v_row)): (
                                usize,
                                (&mut [Complex<T>], &mut [Complex<T>]),
                            )| {
                                for nm in 0..nmdim {
                                    let idx = nm * cols + 4 * tk;
                                    d_row[nm] = Complex::new(spec_tri[idx], spec_tri[idx + 1]);
                                    v_row[nm] = Complex::new(spec_tri[idx + 2], spec_tri[idx + 3]);
                                }
                            };
                            if par_scatter {
                                par_zip2_chunks_mut(
                                    d_tile,
                                    nmdim,
                                    v_tile,
                                    nmdim,
                                    |tk, d_row, v_row| scatter_both((tk, (d_row, v_row))),
                                );
                            } else {
                                d_tile
                                    .chunks_mut(nmdim)
                                    .zip(v_tile.chunks_mut(nmdim))
                                    .enumerate()
                                    .for_each(scatter_both);
                            }
                        }
                    }
                    VectorMode::DivOnly => {
                        if want_div {
                            if let Some(div_all) = out_div.as_deref_mut() {
                                let d_tile = &mut div_all[start * nmdim..(start + tile) * nmdim];
                                let scatter_one = |(tk, d_row): (usize, &mut [Complex<T>])| {
                                    for nm in 0..nmdim {
                                        let idx = nm * cols + 2 * tk;
                                        d_row[nm] = Complex::new(spec_tri[idx], spec_tri[idx + 1]);
                                    }
                                };
                                if par_scatter {
                                    par_chunks_mut(d_tile, nmdim, |tk, row| scatter_one((tk, row)));
                                } else {
                                    d_tile.chunks_mut(nmdim).enumerate().for_each(scatter_one);
                                }
                            }
                        }
                    }
                    VectorMode::VrtOnly => {
                        if want_vrt {
                            if let Some(vrt_all) = out_vrt.as_deref_mut() {
                                let v_tile = &mut vrt_all[start * nmdim..(start + tile) * nmdim];
                                let scatter_one = |(tk, v_row): (usize, &mut [Complex<T>])| {
                                    for nm in 0..nmdim {
                                        let idx = nm * cols + 2 * tk;
                                        v_row[nm] = Complex::new(spec_tri[idx], spec_tri[idx + 1]);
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
                }

                start += tile;
            }
        } else {
            // Non-symmetric fallback accumulates directly into `out_vrt`/`out_div`.
            if let Some(ref mut v) = out_vrt {
                v[..nt * nmdim].fill(T::complex_zero());
            }
            if let Some(ref mut d) = out_div {
                d[..nt * nmdim].fill(T::complex_zero());
            }
            let full_plans = plans;
            let nlat = self.nlat;
            for k in 0..nt {
                let mut r_u = vec![T::ZERO; rb.max_nlon];
                let mut r_v = vec![T::ZERO; rb.max_nlon];
                let mut cpx_buf = vec![T::complex_zero(); rb.max_nlon / 2 + 1];
                let mut scratch = vec![T::complex_zero(); max_r2c_scratch];
                let mut u_fft = vec![T::complex_zero(); nlat * mmax];
                let mut v_fft = vec![T::complex_zero(); nlat * mmax];

                for j in 0..nlat {
                    let row_nlon = self.pl[j];
                    let (off, _) = self.row_range(j, south_to_north);
                    let inv_nlon = T::from_real(1.0 / (row_nlon as f64));
                    for i in 0..row_nlon {
                        r_u[i] = ugrid[[k, off + i]] * inv_nlon;
                        r_v[i] = vgrid[[k, off + i]] * inv_nlon;
                    }
                    let nfreq = row_nlon / 2 + 1;
                    let mlimit = ntrunc.min(row_nlon / 2);
                    let r2c = &full_plans[j].r2c;
                    let slen = r2c.get_scratch_len();
                    run_r2c(
                        r2c.as_ref(),
                        &mut r_u[..row_nlon],
                        &mut cpx_buf[..nfreq],
                        &mut scratch[..slen],
                        "r2c u asym",
                    )?;
                    u_fft[j * mmax..j * mmax + mlimit + 1].copy_from_slice(&cpx_buf[..mlimit + 1]);
                    run_r2c(
                        r2c.as_ref(),
                        &mut r_v[..row_nlon],
                        &mut cpx_buf[..nfreq],
                        &mut scratch[..slen],
                        "r2c v asym",
                    )?;
                    v_fft[j * mmax..j * mmax + mlimit + 1].copy_from_slice(&cpx_buf[..mlimit + 1]);
                }

                for m in 0..mmax {
                    let m_base = spectral_offset(m, ntrunc);
                    let ne = basis_data.p_even.rows_for_m(m, ntrunc);
                    let no = basis_data.p_odd.rows_for_m(m, ntrunc);
                    let pe = basis_data.p_even.block_for_m(m, ntrunc);
                    let po = basis_data.p_odd.block_for_m(m, ntrunc);
                    let dpe = dp_even.block_for_m(m, ntrunc);
                    let dpo = dp_odd.block_for_m(m, ntrunc);
                    for j in 0..nlat {
                        if 2 * m > self.pl[j] {
                            continue;
                        }
                        let uc = u_fft[j * mmax + m];
                        let vc = v_fft[j * mmax + m];
                        let is_south = j >= imid;
                        let j_nh = if is_south { nlat - 1 - j } else { j };
                        // Fortran: `p_scale = m * weight_inv_r_sin(j)`, `dp_scale = weight_inv_r(j)`.
                        let p_sc = (m as f64) * weight_inv_r_sin[j];
                        let dp_sc = weight_inv_r[j];
                        let ure = uc.re.to_f64();
                        let uim = uc.im.to_f64();
                        let vre = vc.re.to_f64();
                        let vim = vc.im.to_f64();

                        for r in 0..ne {
                            let p = pe[r * imid + j_nh].to_f64();
                            let dp = if j_nh < imm1 {
                                let v = dpe[r * imm1 + j_nh].to_f64();
                                if is_south {
                                    -v
                                } else {
                                    v
                                }
                            } else {
                                0.0
                            };
                            let nm = m_base + 2 * r;
                            if let Some(ref mut div) = out_div {
                                let dre = -p_sc * p * uim + dp_sc * dp * vre;
                                let dim = p_sc * p * ure + dp_sc * dp * vim;
                                let idx = k * nmdim + nm;
                                div[idx] =
                                    div[idx] + Complex::new(T::from_real(dre), T::from_real(dim));
                            }
                            if let Some(ref mut vrt) = out_vrt {
                                let vre_out = -dp_sc * dp * ure - p_sc * p * vim;
                                let vim_out = -dp_sc * dp * uim + p_sc * p * vre;
                                let idx = k * nmdim + nm;
                                vrt[idx] = vrt[idx]
                                    + Complex::new(T::from_real(vre_out), T::from_real(vim_out));
                            }
                        }
                        for r in 0..no {
                            let p = if j_nh < imm1 {
                                let v = po[r * imm1 + j_nh].to_f64();
                                if is_south {
                                    -v
                                } else {
                                    v
                                }
                            } else {
                                0.0
                            };
                            let dp = dpo[r * imid + j_nh].to_f64();
                            let nm = m_base + 1 + 2 * r;
                            if let Some(ref mut div) = out_div {
                                let dre = -p_sc * p * uim + dp_sc * dp * vre;
                                let dim = p_sc * p * ure + dp_sc * dp * vim;
                                let idx = k * nmdim + nm;
                                div[idx] =
                                    div[idx] + Complex::new(T::from_real(dre), T::from_real(dim));
                            }
                            if let Some(ref mut vrt) = out_vrt {
                                let vre_out = -dp_sc * dp * ure - p_sc * p * vim;
                                let vim_out = -dp_sc * dp * uim + p_sc * p * vre;
                                let idx = k * nmdim + nm;
                                vrt[idx] = vrt[idx]
                                    + Complex::new(T::from_real(vre_out), T::from_real(vim_out));
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Horizontal gradient of scalar spectral fields, evaluated on a packed reduced Gaussian grid.
    ///
    /// For a scalar `f` with coefficients `a_n^m` the two components returned are
    ///
    /// ```text
    /// ugrad =  1 / (R sin(theta)) * df/dlambda        (zonal component)
    /// vgrad = -1 / R              * df/dtheta         (meridional component, northward)
    /// ```
    ///
    /// and on ring `j` their Fourier coefficients are
    ///
    /// ```text
    /// U_m(j) =  i m / (R sin(theta_j)) * sum_n a_n^m P_n^m(cos theta_j)
    /// V_m(j) = -1 / R * sum_n a_n^m dP_n^m/dtheta(theta_j)
    /// ```
    ///
    /// with `U_0 = 0` and `V_0` real. The rings are then inverse-transformed (`c2r`, length `pl[j]`).
    ///
    /// # Arguments
    /// - `spec`: coefficients, `(nt, nmdim)` in C order.
    /// - `out_u`, `out_v`: outputs, each at least `nt * npoints` elements, `(nt, npoints)` layout.
    /// - `ntrunc`, `south_to_north`: as in `spectogrd`.
    ///
    /// # Errors
    /// - `Err` if `ntrunc >= nlat` (Fortran `ierror = 2`); `nt == 0` returns `Ok(())` (Fortran `ierror = 4`).
    /// - `rsphere <= 0` (Fortran `ierror = 5`) is rejected in `new`; `nmdim` and `ngptot` mismatches
    ///   (Fortran `ierror = 3` and `6`) are not reported here.
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_getgrad
    ///
    /// Difference from Fortran: implemented through `getgrad_batch`; the Fortran factors `two_inv_r`,
    /// `two_inv_r_sin` and the final `0.5` (hrfftb packing) are not needed with `c2r`.
    pub fn getgrad<T: TypedReducedBasis>(
        &self,
        spec: &ndarray::ArrayView2<'_, Complex<T>>,
        out_u: &mut [T],
        out_v: &mut [T],
        ntrunc: usize,
        south_to_north: bool,
    ) -> Result<(), String> {
        self.getgrad_batch(spec, None, out_u, out_v, None, None, ntrunc, south_to_north)
    }

    /// Gradient of two scalar spectral fields (a and b) in one pass.
    ///
    /// Same formulas and layout as `getgrad`; the two fields share the Legendre products and the
    /// FFT loop.
    ///
    /// # Arguments
    /// - `spec_a`, `spec_b`: coefficients, each `(nt, nmdim)`.
    /// - `out_au`, `out_av`: zonal and meridional gradient of a, each `(nt, npoints)`.
    /// - `out_bu`, `out_bv`: zonal and meridional gradient of b, each `(nt, npoints)`.
    /// - `ntrunc`, `south_to_north`: as in `getgrad`.
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_getgrad_pair
    /// (`a_ugrad`, `a_vgrad`, `b_ugrad`, `b_vgrad`).
    pub fn getgrad_pair<T: TypedReducedBasis>(
        &self,
        spec_a: &ndarray::ArrayView2<'_, Complex<T>>,
        spec_b: &ndarray::ArrayView2<'_, Complex<T>>,
        out_au: &mut [T],
        out_av: &mut [T],
        out_bu: &mut [T],
        out_bv: &mut [T],
        ntrunc: usize,
        south_to_north: bool,
    ) -> Result<(), String> {
        self.getgrad_batch(
            spec_a,
            Some(spec_b),
            out_au,
            out_av,
            Some(out_bu),
            Some(out_bv),
            ntrunc,
            south_to_north,
        )
    }

    /// Wind components from vorticity and divergence spectra on a packed reduced Gaussian grid.
    ///
    /// The streamfunction and velocity potential are obtained with the inverse Laplacian,
    /// `psi = invlap(vrt)` and `chi = invlap(div)` (radius `rsphere`), and the wind is
    ///
    /// ```text
    /// u = ugrad(chi) - vgrad(psi)
    /// v = vgrad(chi) + ugrad(psi)
    /// ```
    ///
    /// where `ugrad`/`vgrad` are the gradient components of `getgrad`. This is computed with one
    /// `getgrad_batch` call on the pair `(chi, psi)`.
    ///
    /// # Arguments
    /// - `vrtspec`, `divspec`: vorticity and divergence coefficients, each `(nt, nmdim)`.
    /// - `out_u`, `out_v`: wind components, each at least `nt * npoints` elements, `(nt, npoints)` layout.
    /// - `ntrunc`, `south_to_north`: as in `getgrad`.
    ///
    /// # Errors
    /// - `Err` if `ntrunc >= nlat`; `nt == 0` returns `Ok(())`.
    ///
    /// No direct Fortran counterpart in reduced_gaussian_scalar.f90 or reduced_bindings.f90 (the Fortran
    /// module has `getgrad`, `getgrad_pair` and the invlap routine separately; see invlap.f90).
    pub fn getuv<T: TypedReducedBasis>(
        &self,
        vrtspec: &ndarray::ArrayView2<'_, Complex<T>>,
        divspec: &ndarray::ArrayView2<'_, Complex<T>>,
        out_u: &mut [T],
        out_v: &mut [T],
        ntrunc: usize,
        south_to_north: bool,
    ) -> Result<(), String> {
        let nt = vrtspec.shape()[0];
        let nmdim = nmdim_from_ntrunc(ntrunc);
        if nt == 0 {
            return Ok(());
        }
        if self.symmetric_pl {
            let rb = self.basis::<T>()?;
            let basis_data = rb.ensure_dbasis(ntrunc)?;
            let dp_even = basis_data
                .dp_even
                .as_ref()
                .ok_or_else(|| "dp_even not initialized".to_string())?;
            let dp_odd = basis_data
                .dp_odd
                .as_ref()
                .ok_or_else(|| "dp_odd not initialized".to_string())?;
            let imid = rb.imid;
            let imm1 = rb.imm1;
            let is_odd_nlat = self.nlat % 2 == 1;
            let mmax = ntrunc + 1;
            let inv_r = 1.0 / self.rsphere;

            let first_pair = self.first_pair_slice(mmax);
            let row_plans = self.row_plans::<T>();
            let plans = &row_plans.plans;
            let max_c2r_scratch = row_plans.max_c2r_scratch;
            let nthreads = active_threads();
            let invlap_deg: Vec<T> = build_invlap_factors(ntrunc, self.rsphere);

            let per_field_bytes =
                reduced_vector_synthesis_per_field_bytes(mmax, imid, imm1, 4, 1, T::BYTES);
            let max_tile = compute_tile_size_with_budget(
                per_field_bytes,
                nt,
                synthesis_scratch_budget_bytes(),
            );
            let max_cols = 4 * max_tile;
            let max_imid_stride = padded_stride(imid * max_cols);
            let max_imm1_stride = padded_stride(imm1 * max_cols);

            let mut ws = self.scratch.checkout::<T>();
            let (sp_e, sp_o, sdp_e, sdp_o) = ws.real_quad(
                mmax * max_imid_stride,
                mmax * max_imm1_stride,
                mmax * max_imm1_stride,
                mmax * max_imid_stride,
            );

            let mut start = 0usize;
            while start < nt {
                let tile = (nt - start).min(max_tile);
                let cols = 4 * tile;
                let imid_stride = padded_stride(imid * cols);
                let imm1_stride = padded_stride(imm1 * cols);

                self.fill_grad_harmonics_tile(
                    &basis_data,
                    dp_even,
                    dp_odd,
                    divspec,
                    Some(vrtspec),
                    Some(&invlap_deg),
                    first_pair,
                    start,
                    tile,
                    ntrunc,
                    &mut sp_e[..mmax * imid_stride],
                    &mut sp_o[..mmax * imm1_stride],
                    &mut sdp_e[..mmax * imm1_stride],
                    &mut sdp_o[..mmax * imid_stride],
                )?;

                let init_uv_c2r = || {
                    (
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); max_c2r_scratch],
                    )
                };

                let synth_uv_pair = |tk: usize,
                                     j: usize,
                                     u_n: &mut [Complex<T>],
                                     v_n: &mut [Complex<T>],
                                     u_s: &mut [Complex<T>],
                                     v_s: &mut [Complex<T>],
                                     scratch: &mut [Complex<T>],
                                     dun: &mut [T],
                                     dvn: &mut [T],
                                     dus: &mut [T],
                                     dvs: &mut [T]| {
                    let row_nlon = self.pl[j];
                    let nfreq = row_nlon / 2 + 1;
                    let mlimit = ntrunc.min(row_nlon / 2);
                    let inv_r_sin = inv_r / rb.sin_theta_f64[j];
                    let t_inv_r = T::from_real(inv_r);
                    let chi_off = 2 * tk;
                    let psi_off = 2 * (tile + tk);

                    {
                        let dpe_chi_0 = sdp_e[j * cols + chi_off];
                        let dpo_chi_0 = sdp_o[j * cols + chi_off];
                        let dpe_psi_0 = sdp_e[j * cols + psi_off];
                        let dpo_psi_0 = sdp_o[j * cols + psi_off];
                        u_n[0] = Complex::new(t_inv_r * (dpe_psi_0 + dpo_psi_0), T::ZERO);
                        v_n[0] = Complex::new(-t_inv_r * (dpe_chi_0 + dpo_chi_0), T::ZERO);
                        u_s[0] = Complex::new(t_inv_r * (dpo_psi_0 - dpe_psi_0), T::ZERO);
                        v_s[0] = Complex::new(-t_inv_r * (dpo_chi_0 - dpe_chi_0), T::ZERO);
                    }

                    for m in 1..=mlimit {
                        let pe_base = m * imid_stride + j * cols;
                        let po_base = m * imm1_stride + j * cols;

                        let spe_c_re = sp_e[pe_base + chi_off];
                        let spe_c_im = sp_e[pe_base + chi_off + 1];
                        let spo_c_re = sp_o[po_base + chi_off];
                        let spo_c_im = sp_o[po_base + chi_off + 1];
                        let dpe_c_re = sdp_e[po_base + chi_off];
                        let dpe_c_im = sdp_e[po_base + chi_off + 1];
                        let dpo_c_re = sdp_o[pe_base + chi_off];
                        let dpo_c_im = sdp_o[pe_base + chi_off + 1];

                        let spe_p_re = sp_e[pe_base + psi_off];
                        let spe_p_im = sp_e[pe_base + psi_off + 1];
                        let spo_p_re = sp_o[po_base + psi_off];
                        let spo_p_im = sp_o[po_base + psi_off + 1];
                        let dpe_p_re = sdp_e[po_base + psi_off];
                        let dpe_p_im = sdp_e[po_base + psi_off + 1];
                        let dpo_p_re = sdp_o[pe_base + psi_off];
                        let dpo_p_im = sdp_o[pe_base + psi_off + 1];

                        let m_sc = T::from_real((m as f64) * inv_r_sin);

                        let pc_n_re = spe_c_re + spo_c_re;
                        let pc_n_im = spe_c_im + spo_c_im;
                        let pc_s_re = spe_c_re - spo_c_re;
                        let pc_s_im = spe_c_im - spo_c_im;
                        let dpc_n_re = dpe_c_re + dpo_c_re;
                        let dpc_n_im = dpe_c_im + dpo_c_im;
                        let dpc_s_re = dpo_c_re - dpe_c_re;
                        let dpc_s_im = dpo_c_im - dpe_c_im;

                        let pp_n_re = spe_p_re + spo_p_re;
                        let pp_n_im = spe_p_im + spo_p_im;
                        let pp_s_re = spe_p_re - spo_p_re;
                        let pp_s_im = spe_p_im - spo_p_im;
                        let dpp_n_re = dpe_p_re + dpo_p_re;
                        let dpp_n_im = dpe_p_im + dpo_p_im;
                        let dpp_s_re = dpo_p_re - dpe_p_re;
                        let dpp_s_im = dpo_p_im - dpe_p_im;

                        u_n[m] = Complex::new(
                            -m_sc * pc_n_im + t_inv_r * dpp_n_re,
                            m_sc * pc_n_re + t_inv_r * dpp_n_im,
                        );
                        v_n[m] = Complex::new(
                            -t_inv_r * dpc_n_re - m_sc * pp_n_im,
                            -t_inv_r * dpc_n_im + m_sc * pp_n_re,
                        );
                        u_s[m] = Complex::new(
                            -m_sc * pc_s_im + t_inv_r * dpp_s_re,
                            m_sc * pc_s_re + t_inv_r * dpp_s_im,
                        );
                        v_s[m] = Complex::new(
                            -t_inv_r * dpc_s_re - m_sc * pp_s_im,
                            -t_inv_r * dpc_s_im + m_sc * pp_s_re,
                        );
                    }
                    if mlimit + 1 < nfreq {
                        u_n[mlimit + 1..nfreq].fill(T::complex_zero());
                        v_n[mlimit + 1..nfreq].fill(T::complex_zero());
                        u_s[mlimit + 1..nfreq].fill(T::complex_zero());
                        v_s[mlimit + 1..nfreq].fill(T::complex_zero());
                    }
                    if row_nlon % 2 == 0 {
                        let nyq = row_nlon / 2;
                        u_n[nyq].im = T::ZERO;
                        v_n[nyq].im = T::ZERO;
                        u_s[nyq].im = T::ZERO;
                        v_s[nyq].im = T::ZERO;
                    }

                    let c2r = &plans[j].c2r;
                    let slen = c2r.get_scratch_len();
                    run_c2r(
                        c2r.as_ref(),
                        &mut u_n[..nfreq],
                        dun,
                        &mut scratch[..slen],
                        "c2r uv un",
                    )?;
                    run_c2r(
                        c2r.as_ref(),
                        &mut v_n[..nfreq],
                        dvn,
                        &mut scratch[..slen],
                        "c2r uv vn",
                    )?;
                    run_c2r(
                        c2r.as_ref(),
                        &mut u_s[..nfreq],
                        dus,
                        &mut scratch[..slen],
                        "c2r uv us",
                    )?;
                    run_c2r(
                        c2r.as_ref(),
                        &mut v_s[..nfreq],
                        dvs,
                        &mut scratch[..slen],
                        "c2r uv vs",
                    )
                };

                let synth_uv_eq = |tk: usize,
                                   u_n: &mut [Complex<T>],
                                   v_n: &mut [Complex<T>],
                                   scratch: &mut [Complex<T>],
                                   dueq: &mut [T],
                                   dveq: &mut [T]|
                 -> Result<(), String> {
                    let j = imid - 1;
                    let row_nlon = self.pl[j];
                    let nfreq = row_nlon / 2 + 1;
                    let mlimit = ntrunc.min(row_nlon / 2);
                    let inv_r_sin = inv_r / rb.sin_theta_f64[j];
                    let t_inv_r = T::from_real(inv_r);
                    let chi_off = 2 * tk;
                    let psi_off = 2 * (tile + tk);

                    u_n[0] = Complex::new(t_inv_r * sdp_o[j * cols + psi_off], T::ZERO);
                    v_n[0] = Complex::new(-t_inv_r * sdp_o[j * cols + chi_off], T::ZERO);
                    for m in 1..=mlimit {
                        let pe_base = m * imid_stride + j * cols;
                        let spe_c_re = sp_e[pe_base + chi_off];
                        let spe_c_im = sp_e[pe_base + chi_off + 1];
                        let dpo_c_re = sdp_o[pe_base + chi_off];
                        let dpo_c_im = sdp_o[pe_base + chi_off + 1];

                        let spe_p_re = sp_e[pe_base + psi_off];
                        let spe_p_im = sp_e[pe_base + psi_off + 1];
                        let dpo_p_re = sdp_o[pe_base + psi_off];
                        let dpo_p_im = sdp_o[pe_base + psi_off + 1];

                        let m_sc = T::from_real((m as f64) * inv_r_sin);
                        u_n[m] = Complex::new(
                            -m_sc * spe_c_im + t_inv_r * dpo_p_re,
                            m_sc * spe_c_re + t_inv_r * dpo_p_im,
                        );
                        v_n[m] = Complex::new(
                            -t_inv_r * dpo_c_re - m_sc * spe_p_im,
                            -t_inv_r * dpo_c_im + m_sc * spe_p_re,
                        );
                    }
                    if mlimit + 1 < nfreq {
                        u_n[mlimit + 1..nfreq].fill(T::complex_zero());
                        v_n[mlimit + 1..nfreq].fill(T::complex_zero());
                    }
                    if row_nlon % 2 == 0 {
                        let nyq = row_nlon / 2;
                        u_n[nyq].im = T::ZERO;
                        v_n[nyq].im = T::ZERO;
                    }
                    let c2r = &plans[j].c2r;
                    let slen = c2r.get_scratch_len();
                    run_c2r(
                        c2r.as_ref(),
                        &mut u_n[..nfreq],
                        dueq,
                        &mut scratch[..slen],
                        "c2r uv ueq",
                    )?;
                    run_c2r(
                        c2r.as_ref(),
                        &mut v_n[..nfreq],
                        dveq,
                        &mut scratch[..slen],
                        "c2r uv veq",
                    )
                };

                let out_u_tile = &mut out_u[start * self.npoints..(start + tile) * self.npoints];
                let out_v_tile = &mut out_v[start * self.npoints..(start + tile) * self.npoints];
                let work_elems = 2 * tile * self.npoints;

                if work_elems >= PAR_WORK_THRESHOLD {
                    if tile >= nthreads || tile >= 8 {
                        try_par_zip2_chunks_mut_init(
                            out_u_tile,
                            self.npoints,
                            out_v_tile,
                            self.npoints,
                            init_uv_c2r,
                            |st, tk, u_field, v_field| {
                                let (u_n, v_n, u_s, v_s, scratch) = st;
                                let (mut u_pairs, u_eq) =
                                    self.split_field_pairs(u_field, south_to_north);
                                let (mut v_pairs, v_eq) =
                                    self.split_field_pairs(v_field, south_to_north);
                                for (j, ((dun, dus), (dvn, dvs))) in
                                    u_pairs.iter_mut().zip(v_pairs.iter_mut()).enumerate()
                                {
                                    synth_uv_pair(
                                        tk, j, u_n, v_n, u_s, v_s, scratch, dun, dvn, dus, dvs,
                                    )?;
                                }
                                if is_odd_nlat {
                                    if let (Some(dueq), Some(dveq)) = (u_eq, v_eq) {
                                        synth_uv_eq(tk, u_n, v_n, scratch, dueq, dveq)?;
                                    }
                                }
                                Ok(())
                            },
                        )?;
                    } else {
                        for (tk, (u_field, v_field)) in out_u_tile
                            .chunks_mut(self.npoints)
                            .zip(out_v_tile.chunks_mut(self.npoints))
                            .enumerate()
                        {
                            let (u_pairs, u_eq) = self.split_field_pairs(u_field, south_to_north);
                            let (v_pairs, v_eq) = self.split_field_pairs(v_field, south_to_north);
                            let mut uv_pairs: Vec<_> =
                                u_pairs.into_iter().zip(v_pairs.into_iter()).collect();
                            try_par_slice_mut_init(
                                &mut uv_pairs,
                                1,
                                init_uv_c2r,
                                |st, j, ((dun, dus), (dvn, dvs))| {
                                    let (u_n, v_n, u_s, v_s, scratch) = st;
                                    synth_uv_pair(
                                        tk, j, u_n, v_n, u_s, v_s, scratch, dun, dvn, dus, dvs,
                                    )
                                },
                            )?;
                            if is_odd_nlat {
                                if let (Some(dueq), Some(dveq)) = (u_eq, v_eq) {
                                    let (mut u_n, mut v_n, _, _, mut scratch) = init_uv_c2r();
                                    synth_uv_eq(tk, &mut u_n, &mut v_n, &mut scratch, dueq, dveq)?;
                                }
                            }
                        }
                    }
                } else {
                    let (mut u_n, mut v_n, mut u_s, mut v_s, mut scratch) = init_uv_c2r();
                    for (tk, (u_field, v_field)) in out_u_tile
                        .chunks_mut(self.npoints)
                        .zip(out_v_tile.chunks_mut(self.npoints))
                        .enumerate()
                    {
                        let (mut u_pairs, u_eq) = self.split_field_pairs(u_field, south_to_north);
                        let (mut v_pairs, v_eq) = self.split_field_pairs(v_field, south_to_north);
                        for (j, ((dun, dus), (dvn, dvs))) in
                            u_pairs.iter_mut().zip(v_pairs.iter_mut()).enumerate()
                        {
                            synth_uv_pair(
                                tk,
                                j,
                                &mut u_n,
                                &mut v_n,
                                &mut u_s,
                                &mut v_s,
                                &mut scratch,
                                dun,
                                dvn,
                                dus,
                                dvs,
                            )?;
                        }
                        if is_odd_nlat {
                            if let (Some(dueq), Some(dveq)) = (u_eq, v_eq) {
                                synth_uv_eq(tk, &mut u_n, &mut v_n, &mut scratch, dueq, dveq)?;
                            }
                        }
                    }
                }

                start += tile;
            }
            return Ok(());
        }

        // Non-symmetric fallback: compute psi/chi spectra, run `getgrad_batch`, and combine u/v.
        let mut psispec = vec![T::complex_zero(); nt * nmdim];
        let mut chispec = vec![T::complex_zero(); nt * nmdim];
        if let Some(vrt_s) = vrtspec.as_slice() {
            apply_invlap_batch(vrt_s, &mut psispec, nt, nmdim, ntrunc, self.rsphere);
        } else {
            let mut vrt_c = Vec::with_capacity(nt * nmdim);
            for k in 0..nt {
                for nm in 0..nmdim {
                    vrt_c.push(vrtspec[[k, nm]]);
                }
            }
            apply_invlap_batch(&vrt_c, &mut psispec, nt, nmdim, ntrunc, self.rsphere);
        }
        if let Some(div_s) = divspec.as_slice() {
            apply_invlap_batch(div_s, &mut chispec, nt, nmdim, ntrunc, self.rsphere);
        } else {
            let mut div_c = Vec::with_capacity(nt * nmdim);
            for k in 0..nt {
                for nm in 0..nmdim {
                    div_c.push(divspec[[k, nm]]);
                }
            }
            apply_invlap_batch(&div_c, &mut chispec, nt, nmdim, ntrunc, self.rsphere);
        }

        let psi_view =
            ndarray::ArrayView2::from_shape((nt, nmdim), &psispec).map_err(|e| e.to_string())?;
        let chi_view =
            ndarray::ArrayView2::from_shape((nt, nmdim), &chispec).map_err(|e| e.to_string())?;

        let mut u_psi = vec![T::ZERO; nt * self.npoints];
        let mut v_psi = vec![T::ZERO; nt * self.npoints];
        self.getgrad_batch(
            &chi_view,
            Some(&psi_view),
            out_u,
            out_v,
            Some(&mut u_psi),
            Some(&mut v_psi),
            ntrunc,
            south_to_north,
        )?;

        if out_u.len() >= 131_072 {
            par_chunks_mut(out_u, 4096, |chunk_idx, u_chunk| {
                let start = chunk_idx * 4096;
                for (u, &vp) in u_chunk.iter_mut().zip(&v_psi[start..]) {
                    *u = *u - vp;
                }
            });
            par_chunks_mut(out_v, 4096, |chunk_idx, v_chunk| {
                let start = chunk_idx * 4096;
                for (v, &up) in v_chunk.iter_mut().zip(&u_psi[start..]) {
                    *v = *v + up;
                }
            });
        } else {
            for (u, &vp) in out_u.iter_mut().zip(v_psi.iter()) {
                *u = *u - vp;
            }
            for (v, &up) in out_v.iter_mut().zip(u_psi.iter()) {
                *v = *v + up;
            }
        }
        Ok(())
    }

    /// Compute the parity-split Legendre products (`sp_e`, `sp_o`, `sdp_e`, `sdp_o`) for one
    /// symmetric reduced-grid tile in a single merged pass over `m`, skipping polar rings where
    /// `2 * m > pl[j]`. Optionally multiplies spectral coefficients by `scale_by_deg[n]` on pack.
    #[allow(clippy::too_many_arguments)]
    fn fill_grad_harmonics_tile<T: TypedReducedBasis>(
        &self,
        basis_data: &spharm_math::ReducedBasisData<T>,
        dp_even: &spharm_math::ParityTable<T>,
        dp_odd: &spharm_math::ParityTable<T>,
        spec_a: &ndarray::ArrayView2<'_, Complex<T>>,
        spec_b: Option<&ndarray::ArrayView2<'_, Complex<T>>>,
        scale_by_deg: Option<&[T]>,
        first_pair: &[usize],
        start: usize,
        tile: usize,
        ntrunc: usize,
        sp_e: &mut [T],
        sp_o: &mut [T],
        sdp_e: &mut [T],
        sdp_o: &mut [T],
    ) -> Result<(), String> {
        let rb = self.basis::<T>()?;
        let imid = rb.imid;
        let imm1 = rb.imm1;
        let mmax = ntrunc + 1;
        let nfields_per_k = if spec_b.is_some() { 2 } else { 1 };
        let eff_t = tile * nfields_per_k;
        let cols = 2 * eff_t;
        let imid_stride = padded_stride(imid * cols);
        let imm1_stride = padded_stride(imm1 * cols);
        let max_rows = basis_data
            .p_even
            .rows_for_m(0, ntrunc)
            .max(basis_data.p_odd.rows_for_m(0, ntrunc))
            .max(1);
        let par_m = mmax * imid * cols >= PAR_WORK_THRESHOLD;

        let do_m = |spec_m: &mut Vec<T>,
                    (m, ((spe_m, sdpo_m), (spo_m, sdpe_m))): (
            usize,
            ((&mut [T], &mut [T]), (&mut [T], &mut [T])),
        )| {
            let m_base = spectral_offset(m, ntrunc);
            let j0_imid = first_pair[m].min(imid);
            let j0_imm1 = first_pair[m].min(imm1);

            let ne = basis_data.p_even.rows_for_m(m, ntrunc);
            if ne == 0 || imid == 0 {
                spe_m[..imid * cols].fill(T::ZERO);
                sdpe_m[..imm1 * cols].fill(T::ZERO);
            } else {
                for r in 0..ne {
                    let nm = m_base + 2 * r;
                    let deg_scale = scale_by_deg.map_or(T::ONE, |deg| deg[m + 2 * r]);
                    let dst = &mut spec_m[r * cols..(r + 1) * cols];
                    for tk in 0..tile {
                        let ca = spec_a[[start + tk, nm]];
                        dst[2 * tk] = ca.re * deg_scale;
                        dst[2 * tk + 1] = if m == 0 { T::ZERO } else { ca.im * deg_scale };
                        if let Some(sb) = spec_b {
                            let cb = sb[[start + tk, nm]];
                            let idx = tile + tk;
                            dst[2 * idx] = cb.re * deg_scale;
                            dst[2 * idx + 1] = if m == 0 { T::ZERO } else { cb.im * deg_scale };
                        }
                    }
                }
                let pe_blk = basis_data.p_even.block_for_m(m, ntrunc);
                T::faer_gemm_subrows_t(
                    spe_m,
                    imid,
                    cols,
                    Accum::Replace,
                    pe_blk,
                    ne,
                    spec_m,
                    j0_imid,
                );
                if imm1 > 0 {
                    let dpe_blk = dp_even.block_for_m(m, ntrunc);
                    T::faer_gemm_subrows_t(
                        sdpe_m,
                        imm1,
                        cols,
                        Accum::Replace,
                        dpe_blk,
                        ne,
                        spec_m,
                        j0_imm1,
                    );
                }
            }

            let no = basis_data.p_odd.rows_for_m(m, ntrunc);
            if no == 0 || imid == 0 {
                spo_m[..imm1 * cols].fill(T::ZERO);
                sdpo_m[..imid * cols].fill(T::ZERO);
            } else {
                for r in 0..no {
                    let nm = m_base + 1 + 2 * r;
                    let deg_scale = scale_by_deg.map_or(T::ONE, |deg| deg[m + 1 + 2 * r]);
                    let dst = &mut spec_m[r * cols..(r + 1) * cols];
                    for tk in 0..tile {
                        let ca = spec_a[[start + tk, nm]];
                        dst[2 * tk] = ca.re * deg_scale;
                        dst[2 * tk + 1] = if m == 0 { T::ZERO } else { ca.im * deg_scale };
                        if let Some(sb) = spec_b {
                            let cb = sb[[start + tk, nm]];
                            let idx = tile + tk;
                            dst[2 * idx] = cb.re * deg_scale;
                            dst[2 * idx + 1] = if m == 0 { T::ZERO } else { cb.im * deg_scale };
                        }
                    }
                }
                if imm1 > 0 {
                    let po_blk = basis_data.p_odd.block_for_m(m, ntrunc);
                    T::faer_gemm_subrows_t(
                        spo_m,
                        imm1,
                        cols,
                        Accum::Replace,
                        po_blk,
                        no,
                        spec_m,
                        j0_imm1,
                    );
                }
                let dpo_blk = dp_odd.block_for_m(m, ntrunc);
                T::faer_gemm_subrows_t(
                    sdpo_m,
                    imid,
                    cols,
                    Accum::Replace,
                    dpo_blk,
                    no,
                    spec_m,
                    j0_imid,
                );
            }
        };

        if par_m {
            par_zip4_chunks_mut_init(
                &mut sp_e[..mmax * imid_stride],
                imid_stride,
                &mut sdp_o[..mmax * imid_stride],
                imid_stride,
                &mut sp_o[..mmax * imm1_stride],
                imm1_stride,
                &mut sdp_e[..mmax * imm1_stride],
                imm1_stride,
                || vec![T::ZERO; max_rows * cols],
                |spec_m, m, a, b, c, d| do_m(spec_m, (m, ((a, b), (c, d)))),
            );
        } else {
            let mut spec_m = vec![T::ZERO; max_rows * cols];
            for (m, pair) in sp_e[..mmax * imid_stride]
                .chunks_mut(imid_stride)
                .zip(sdp_o[..mmax * imid_stride].chunks_mut(imid_stride))
                .zip(
                    sp_o[..mmax * imm1_stride]
                        .chunks_mut(imm1_stride)
                        .zip(sdp_e[..mmax * imm1_stride].chunks_mut(imm1_stride)),
                )
                .enumerate()
            {
                do_m(&mut spec_m, (m, pair));
            }
        }
        Ok(())
    }

    /// Shared implementation of `getgrad` and `getgrad_pair`; `spec_b`, `out_bu` and `out_bv` are `None`
    /// for a single field.
    ///
    /// For symmetric `pl` the parity-split products give, per wavenumber `m` and ring pair,
    ///
    /// ```text
    /// sp  = sum_n a_n^m P_n^m(j)             (even and odd n - m parts)
    /// sdp = sum_n a_n^m dP_n^m/dtheta(j)     (even and odd n - m parts)
    /// north: P = Pe + Po,  dP = dPe + dPo
    /// south: P = Pe - Po,  dP = dPo - dPe
    /// ```
    ///
    /// because `P_n^m` has the parity of `n - m` about the equator and `dP_n^m/dtheta` the opposite one.
    /// The ring spectra are `U_m = i m / (R sin theta) * P` and `V_m = -dP / R` (see `getgrad`).
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_getgrad and reduced_gaussian_getgrad_pair
    /// (`sum_p_*`, `sum_dp_*`, `sum_p_*_s`, `sum_dp_*_s` with the southern signs flipped).
    /// Difference from Fortran: `c2r` replaces `hrfftb`; the pair case stacks field b after field a
    /// in the matrix columns (`idx = tile + tk`).
    #[allow(clippy::too_many_arguments)]
    fn getgrad_batch<T: TypedReducedBasis>(
        &self,
        spec_a: &ndarray::ArrayView2<'_, Complex<T>>,
        spec_b: Option<&ndarray::ArrayView2<'_, Complex<T>>>,
        out_au: &mut [T],
        out_av: &mut [T],
        mut out_bu: Option<&mut [T]>,
        mut out_bv: Option<&mut [T]>,
        ntrunc: usize,
        south_to_north: bool,
    ) -> Result<(), String> {
        let nt = spec_a.shape()[0];
        if nt == 0 {
            return Ok(());
        }
        let rb = self.basis::<T>()?;
        let basis_data = rb.ensure_dbasis(ntrunc)?;
        let dp_even = basis_data
            .dp_even
            .as_ref()
            .ok_or_else(|| "dp_even not initialized".to_string())?;
        let dp_odd = basis_data
            .dp_odd
            .as_ref()
            .ok_or_else(|| "dp_odd not initialized".to_string())?;
        let imid = rb.imid;
        let imm1 = rb.imm1;
        let pair_count = rb.pair_count;
        let is_odd_nlat = self.nlat % 2 == 1;
        let mmax = ntrunc + 1;
        let has_pair = spec_b.is_some();
        let nfields_per_k = if has_pair { 2 } else { 1 };
        let inv_r = 1.0 / self.rsphere;

        let first_pair = self.first_pair_slice(mmax);
        let row_plans = self.row_plans::<T>();
        let plans = &row_plans.plans;
        let max_c2r_scratch = row_plans.max_c2r_scratch;
        let nthreads = active_threads();

        if self.symmetric_pl {
            let per_field_bytes = reduced_vector_synthesis_per_field_bytes(
                mmax,
                imid,
                imm1,
                2,
                nfields_per_k,
                T::BYTES,
            );
            let max_tile = compute_tile_size_with_budget(
                per_field_bytes,
                nt,
                synthesis_scratch_budget_bytes(),
            );
            let max_cols = 2 * max_tile * nfields_per_k;
            let max_imid_stride = padded_stride(imid * max_cols);
            let max_imm1_stride = padded_stride(imm1 * max_cols);

            let mut ws = self.scratch.checkout::<T>();
            let (sp_e, sp_o, sdp_e, sdp_o) = ws.real_quad(
                mmax * max_imid_stride,
                mmax * max_imm1_stride,
                mmax * max_imm1_stride,
                mmax * max_imid_stride,
            );

            let mut start = 0usize;
            while start < nt {
                let tile = (nt - start).min(max_tile);
                let eff_t = tile * nfields_per_k;
                let cols = 2 * eff_t;
                let imid_stride = padded_stride(imid * cols);
                let imm1_stride = padded_stride(imm1 * cols);
                let work_elems = 2 * eff_t * self.npoints;

                self.fill_grad_harmonics_tile(
                    &basis_data,
                    dp_even,
                    dp_odd,
                    spec_a,
                    spec_b,
                    None,
                    first_pair,
                    start,
                    tile,
                    ntrunc,
                    &mut sp_e[..mmax * imid_stride],
                    &mut sp_o[..mmax * imm1_stride],
                    &mut sdp_e[..mmax * imm1_stride],
                    &mut sdp_o[..mmax * imid_stride],
                )?;

                let init_grad_c2r = || {
                    (
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); rb.max_nlon / 2 + 1],
                        vec![T::complex_zero(); max_c2r_scratch],
                    )
                };

                let synth_grad_pair = |ek: usize,
                                       j: usize,
                                       u_n: &mut [Complex<T>],
                                       v_n: &mut [Complex<T>],
                                       u_s: &mut [Complex<T>],
                                       v_s: &mut [Complex<T>],
                                       scratch: &mut [Complex<T>],
                                       dun: &mut [T],
                                       dvn: &mut [T],
                                       dus: &mut [T],
                                       dvs: &mut [T]| {
                    let row_nlon = self.pl[j];
                    let nfreq = row_nlon / 2 + 1;
                    let mlimit = ntrunc.min(row_nlon / 2);
                    let inv_r_sin = inv_r / rb.sin_theta_f64[j];
                    let t_inv_r = T::from_real(inv_r);

                    // `m = 0`: `U_0 = 0` and `V_0 = -dP / R` is real.
                    {
                        let dpe_0 = sdp_e[j * cols + 2 * ek];
                        let dpo_0 = sdp_o[j * cols + 2 * ek];
                        u_n[0] = T::complex_zero();
                        u_s[0] = T::complex_zero();
                        v_n[0] = Complex::new(-t_inv_r * (dpe_0 + dpo_0), T::ZERO);
                        v_s[0] = Complex::new(-t_inv_r * (dpo_0 - dpe_0), T::ZERO);
                    }

                    // `m >= 1`: `U_m = i * m / (R sin theta) * P`, `V_m = -dP / R`.
                    for m in 1..=mlimit {
                        let pe_idx = m * imid_stride + j * cols + 2 * ek;
                        let po_idx = m * imm1_stride + j * cols + 2 * ek;
                        let spe_re = sp_e[pe_idx];
                        let spe_im = sp_e[pe_idx + 1];
                        let spo_re = sp_o[po_idx];
                        let spo_im = sp_o[po_idx + 1];
                        let dpe_re = sdp_e[po_idx];
                        let dpe_im = sdp_e[po_idx + 1];
                        let dpo_re = sdp_o[pe_idx];
                        let dpo_im = sdp_o[pe_idx + 1];

                        let m_sc = T::from_real((m as f64) * inv_r_sin);
                        let p_n_re = spe_re + spo_re;
                        let p_n_im = spe_im + spo_im;
                        let p_s_re = spe_re - spo_re;
                        let p_s_im = spe_im - spo_im;

                        let dp_n_re = dpe_re + dpo_re;
                        let dp_n_im = dpe_im + dpo_im;
                        let dp_s_re = dpo_re - dpe_re;
                        let dp_s_im = dpo_im - dpe_im;

                        u_n[m] = Complex::new(-m_sc * p_n_im, m_sc * p_n_re);
                        v_n[m] = Complex::new(-t_inv_r * dp_n_re, -t_inv_r * dp_n_im);
                        u_s[m] = Complex::new(-m_sc * p_s_im, m_sc * p_s_re);
                        v_s[m] = Complex::new(-t_inv_r * dp_s_re, -t_inv_r * dp_s_im);
                    }
                    if mlimit + 1 < nfreq {
                        u_n[mlimit + 1..nfreq].fill(T::complex_zero());
                        v_n[mlimit + 1..nfreq].fill(T::complex_zero());
                        u_s[mlimit + 1..nfreq].fill(T::complex_zero());
                        v_s[mlimit + 1..nfreq].fill(T::complex_zero());
                    }

                    if row_nlon % 2 == 0 {
                        let nyq = row_nlon / 2;
                        u_n[nyq].im = T::ZERO;
                        v_n[nyq].im = T::ZERO;
                        u_s[nyq].im = T::ZERO;
                        v_s[nyq].im = T::ZERO;
                    }

                    let c2r = &plans[j].c2r;
                    let slen = c2r.get_scratch_len();
                    run_c2r(
                        c2r.as_ref(),
                        &mut u_n[..nfreq],
                        dun,
                        &mut scratch[..slen],
                        "c2r un",
                    )?;
                    run_c2r(
                        c2r.as_ref(),
                        &mut v_n[..nfreq],
                        dvn,
                        &mut scratch[..slen],
                        "c2r vn",
                    )?;
                    run_c2r(
                        c2r.as_ref(),
                        &mut u_s[..nfreq],
                        dus,
                        &mut scratch[..slen],
                        "c2r us",
                    )?;
                    run_c2r(
                        c2r.as_ref(),
                        &mut v_s[..nfreq],
                        dvs,
                        &mut scratch[..slen],
                        "c2r vs",
                    )
                };

                let synth_grad_eq = |ek: usize,
                                     u_n: &mut [Complex<T>],
                                     v_n: &mut [Complex<T>],
                                     scratch: &mut [Complex<T>],
                                     dueq: &mut [T],
                                     dveq: &mut [T]|
                 -> Result<(), String> {
                    let j = imid - 1;
                    let row_nlon = self.pl[j];
                    let nfreq = row_nlon / 2 + 1;
                    let mlimit = ntrunc.min(row_nlon / 2);
                    let inv_r_sin = inv_r / rb.sin_theta_f64[j];
                    let t_inv_r = T::from_real(inv_r);

                    u_n[0] = T::complex_zero();
                    v_n[0] = Complex::new(-t_inv_r * sdp_o[j * cols + 2 * ek], T::ZERO);
                    for m in 1..=mlimit {
                        let pe_idx = m * imid_stride + j * cols + 2 * ek;
                        let spe_re = sp_e[pe_idx];
                        let spe_im = sp_e[pe_idx + 1];
                        let dpo_re = sdp_o[pe_idx];
                        let dpo_im = sdp_o[pe_idx + 1];
                        let m_sc = T::from_real((m as f64) * inv_r_sin);
                        u_n[m] = Complex::new(-m_sc * spe_im, m_sc * spe_re);
                        v_n[m] = Complex::new(-t_inv_r * dpo_re, -t_inv_r * dpo_im);
                    }
                    if mlimit + 1 < nfreq {
                        u_n[mlimit + 1..nfreq].fill(T::complex_zero());
                        v_n[mlimit + 1..nfreq].fill(T::complex_zero());
                    }
                    if row_nlon % 2 == 0 {
                        let nyq = row_nlon / 2;
                        u_n[nyq].im = T::ZERO;
                        v_n[nyq].im = T::ZERO;
                    }
                    let c2r = &plans[j].c2r;
                    let slen = c2r.get_scratch_len();
                    run_c2r(
                        c2r.as_ref(),
                        &mut u_n[..nfreq],
                        dueq,
                        &mut scratch[..slen],
                        "c2r ueq",
                    )?;
                    run_c2r(
                        c2r.as_ref(),
                        &mut v_n[..nfreq],
                        dveq,
                        &mut scratch[..slen],
                        "c2r veq",
                    )
                };

                let run_field_seq = |ek: usize,
                                     st: &mut (
                    Vec<Complex<T>>,
                    Vec<Complex<T>>,
                    Vec<Complex<T>>,
                    Vec<Complex<T>>,
                    Vec<Complex<T>>,
                ),
                                     u_field: &mut [T],
                                     v_field: &mut [T]|
                 -> Result<(), String> {
                    let (u_n, v_n, u_s, v_s, scratch) = st;
                    let (mut u_pairs, u_eq) = self.split_field_pairs(u_field, south_to_north);
                    let (mut v_pairs, v_eq) = self.split_field_pairs(v_field, south_to_north);
                    for j in 0..pair_count {
                        let (dun, dus) = &mut u_pairs[j];
                        let (dvn, dvs) = &mut v_pairs[j];
                        synth_grad_pair(ek, j, u_n, v_n, u_s, v_s, scratch, dun, dvn, dus, dvs)?;
                    }
                    if is_odd_nlat {
                        if let (Some(dueq), Some(dveq)) = (u_eq, v_eq) {
                            synth_grad_eq(ek, u_n, v_n, scratch, dueq, dveq)?;
                        }
                    }
                    Ok(())
                };

                let au_tile = &mut out_au[start * self.npoints..(start + tile) * self.npoints];
                let av_tile = &mut out_av[start * self.npoints..(start + tile) * self.npoints];
                let bu_tile = out_bu
                    .as_deref_mut()
                    .map(|sl| &mut sl[start * self.npoints..(start + tile) * self.npoints]);
                let bv_tile = out_bv
                    .as_deref_mut()
                    .map(|sl| &mut sl[start * self.npoints..(start + tile) * self.npoints]);

                if work_elems >= PAR_WORK_THRESHOLD {
                    if eff_t >= nthreads || eff_t >= 8 {
                        if let (Some(but), Some(bvt)) = (bu_tile, bv_tile) {
                            try_par_zip4_chunks_mut_init(
                                au_tile,
                                self.npoints,
                                av_tile,
                                self.npoints,
                                but,
                                self.npoints,
                                bvt,
                                self.npoints,
                                init_grad_c2r,
                                |st, tk, au_f, av_f, bu_f, bv_f| {
                                    run_field_seq(tk, st, au_f, av_f)?;
                                    run_field_seq(tile + tk, st, bu_f, bv_f)
                                },
                            )?;
                        } else {
                            try_par_zip2_chunks_mut_init(
                                au_tile,
                                self.npoints,
                                av_tile,
                                self.npoints,
                                init_grad_c2r,
                                |st, ek, u_f, v_f| run_field_seq(ek, st, u_f, v_f),
                            )?;
                        }
                    } else {
                        let run_one_par_rows = |ek: usize,
                                                u_field: &mut [T],
                                                v_field: &mut [T]|
                         -> Result<(), String> {
                            let (u_pairs, u_eq) = self.split_field_pairs(u_field, south_to_north);
                            let (v_pairs, v_eq) = self.split_field_pairs(v_field, south_to_north);
                            let mut uv_pairs: Vec<_> =
                                u_pairs.into_iter().zip(v_pairs.into_iter()).collect();
                            try_par_slice_mut_init(
                                &mut uv_pairs,
                                1,
                                init_grad_c2r,
                                |st, j, ((dun, dus), (dvn, dvs))| {
                                    let (u_n, v_n, u_s, v_s, scratch) = st;
                                    synth_grad_pair(
                                        ek, j, u_n, v_n, u_s, v_s, scratch, dun, dvn, dus, dvs,
                                    )
                                },
                            )?;
                            if is_odd_nlat {
                                if let (Some(dueq), Some(dveq)) = (u_eq, v_eq) {
                                    let (mut u_n, mut v_n, _, _, mut scratch) = init_grad_c2r();
                                    synth_grad_eq(
                                        ek,
                                        &mut u_n,
                                        &mut v_n,
                                        &mut scratch,
                                        dueq,
                                        dveq,
                                    )?;
                                }
                            }
                            Ok(())
                        };
                        for (tk, (u_f, v_f)) in au_tile
                            .chunks_mut(self.npoints)
                            .zip(av_tile.chunks_mut(self.npoints))
                            .enumerate()
                        {
                            run_one_par_rows(tk, u_f, v_f)?;
                        }
                        if let (Some(but), Some(bvt)) = (bu_tile, bv_tile) {
                            for (tk, (u_f, v_f)) in but
                                .chunks_mut(self.npoints)
                                .zip(bvt.chunks_mut(self.npoints))
                                .enumerate()
                            {
                                run_one_par_rows(tile + tk, u_f, v_f)?;
                            }
                        }
                    }
                } else {
                    let mut st = init_grad_c2r();
                    for (tk, (u_f, v_f)) in au_tile
                        .chunks_mut(self.npoints)
                        .zip(av_tile.chunks_mut(self.npoints))
                        .enumerate()
                    {
                        run_field_seq(tk, &mut st, u_f, v_f)?;
                    }
                    if let (Some(but), Some(bvt)) = (bu_tile, bv_tile) {
                        for (tk, (u_f, v_f)) in but
                            .chunks_mut(self.npoints)
                            .zip(bvt.chunks_mut(self.npoints))
                            .enumerate()
                        {
                            run_field_seq(tile + tk, &mut st, u_f, v_f)?;
                        }
                    }
                }

                start += tile;
            }
        } else {
            // Non-symmetric fallback
            // This branch is the Fortran algorithm for non-symmetric `pl`: a direct `P` and `dP/dtheta` sum per
            // ring and `m` (with `2 * m <= pl(j)`), then one inverse FFT per ring.
            let full_plans = plans;
            let nlat = self.nlat;
            let run_one = |spec: &ndarray::ArrayView2<'_, Complex<T>>,
                           u_out: &mut [T],
                           v_out: &mut [T]|
             -> Result<(), String> {
                try_par_zip2_chunks_mut_init(
                    &mut u_out[..nt * self.npoints],
                    self.npoints,
                    &mut v_out[..nt * self.npoints],
                    self.npoints,
                    || (),
                    |(), k, uo, vo| {
                        let mut u_c = vec![T::complex_zero(); rb.max_nlon / 2 + 1];
                        let mut v_c = vec![T::complex_zero(); rb.max_nlon / 2 + 1];
                        let mut scratch = vec![T::complex_zero(); max_c2r_scratch];
                        for j in 0..nlat {
                            let row_nlon = self.pl[j];
                            let nfreq = row_nlon / 2 + 1;
                            let mlimit = ntrunc.min(row_nlon / 2);
                            let inv_r_sin = inv_r / rb.sin_theta_f64[j];
                            let is_south = j >= imid;
                            let j_nh = if is_south { nlat - 1 - j } else { j };
                            u_c[..nfreq].fill(T::complex_zero());
                            v_c[..nfreq].fill(T::complex_zero());

                            for m in 0..=mlimit {
                                let m_base = spectral_offset(m, ntrunc);
                                let ne = basis_data.p_even.rows_for_m(m, ntrunc);
                                let no = basis_data.p_odd.rows_for_m(m, ntrunc);
                                let pe = basis_data.p_even.block_for_m(m, ntrunc);
                                let po = basis_data.p_odd.block_for_m(m, ntrunc);
                                let dpe = dp_even.block_for_m(m, ntrunc);
                                let dpo = dp_odd.block_for_m(m, ntrunc);
                                let mut p_re = 0.0_f64;
                                let mut p_im = 0.0_f64;
                                let mut dp_re = 0.0_f64;
                                let mut dp_im = 0.0_f64;
                                for r in 0..ne {
                                    let p = pe[r * imid + j_nh].to_f64();
                                    let dp = if j_nh < imm1 {
                                        let v = dpe[r * imm1 + j_nh].to_f64();
                                        if is_south {
                                            -v
                                        } else {
                                            v
                                        }
                                    } else {
                                        0.0
                                    };
                                    let c = spec[[k, m_base + 2 * r]];
                                    p_re += c.re.to_f64() * p;
                                    p_im += c.im.to_f64() * p;
                                    dp_re += c.re.to_f64() * dp;
                                    dp_im += c.im.to_f64() * dp;
                                }
                                for r in 0..no {
                                    let p = if j_nh < imm1 {
                                        let v = po[r * imm1 + j_nh].to_f64();
                                        if is_south {
                                            -v
                                        } else {
                                            v
                                        }
                                    } else {
                                        0.0
                                    };
                                    let dp = dpo[r * imid + j_nh].to_f64();
                                    let c = spec[[k, m_base + 1 + 2 * r]];
                                    p_re += c.re.to_f64() * p;
                                    p_im += c.im.to_f64() * p;
                                    dp_re += c.re.to_f64() * dp;
                                    dp_im += c.im.to_f64() * dp;
                                }
                                // Fortran: `m == 0` writes only `v_cos(0) = -sum_dp_real * inv_r`; `m > 0` writes the full
                                // `u` and `v` coefficients.
                                if m == 0 {
                                    v_c[0] = Complex::new(T::from_real(-inv_r * dp_re), T::ZERO);
                                } else {
                                    let m_sc = (m as f64) * inv_r_sin;
                                    u_c[m] = Complex::new(
                                        T::from_real(-m_sc * p_im),
                                        T::from_real(m_sc * p_re),
                                    );
                                    v_c[m] = Complex::new(
                                        T::from_real(-inv_r * dp_re),
                                        T::from_real(-inv_r * dp_im),
                                    );
                                }
                            }
                            if row_nlon % 2 == 0 {
                                let nyq = row_nlon / 2;
                                u_c[nyq].im = T::ZERO;
                                v_c[nyq].im = T::ZERO;
                            }
                            let c2r = &full_plans[j].c2r;
                            let slen = c2r.get_scratch_len();
                            let (off, _) = self.row_range(j, south_to_north);
                            run_c2r(
                                c2r.as_ref(),
                                &mut u_c[..nfreq],
                                &mut uo[off..off + row_nlon],
                                &mut scratch[..slen],
                                "c2r u asym",
                            )?;
                            run_c2r(
                                c2r.as_ref(),
                                &mut v_c[..nfreq],
                                &mut vo[off..off + row_nlon],
                                &mut scratch[..slen],
                                "c2r v asym",
                            )?;
                        }
                        Ok::<(), String>(())
                    },
                )
            };
            run_one(spec_a, out_au, out_av)?;
            if let (Some(sb), Some(bu), Some(bv)) =
                (spec_b, out_bu.as_deref_mut(), out_bv.as_deref_mut())
            {
                run_one(sb, bu, bv)?;
            }
        }

        Ok(())
    }
}

/// Matrix product restricted to ring pairs `j0..stride`.
///
/// Computes `dst (nrows x ncols) (=|+=) p_blk[:, j0..] * rhs[j0.., :]`, where `p_blk` is the
/// row-major `(nrows, stride)` parity block of one wavenumber `m` and `rhs` is `(stride, ncols)`.
/// Rows before `j0` belong to rings with `2 * m > pl[j]` and carry no wavenumber `m`.
/// `accum` selects replace or accumulate.
///
/// No direct Fortran counterpart (it replaces the Fortran loop that starts at `first_pair_for_m(m)`).
fn gemm_subcols<T: FaerGemmFloat>(
    dst: &mut [T],
    nrows: usize,
    ncols: usize,
    accum: Accum,
    p_blk: &[T],
    stride: usize,
    rhs: &[T],
    j0: usize,
) {
    T::faer_gemm_subcols(dst, nrows, ncols, accum, p_blk, stride, rhs, j0);
}

/// Selects the per-precision Legendre basis and FFT plan cache stored in `ReducedEngine`.
///
/// Implemented for `f32` and `f64`, so one engine serves both precisions. No direct Fortran
/// counterpart (the Fortran code uses single precision `real` arrays with `double precision`
/// accumulators).
pub trait TypedReducedBasis: FaerGemmFloat {
    fn get_basis(engine: &ReducedEngine) -> Result<&ReducedRowBasis<Self>, String>;
    fn get_row_plans(engine: &ReducedEngine) -> &ReducedRowPlans<Self>;
}

fn build_row_plans<T: ShtFloat>(
    pl: &[usize],
    symmetric_pl: bool,
    fft: &FftCache<T>,
) -> ReducedRowPlans<T> {
    let count = if symmetric_pl {
        (pl.len() + 1) / 2
    } else {
        pl.len()
    };
    let mut plans = Vec::with_capacity(count);
    let mut max_r2c_scratch = 0usize;
    let mut max_c2r_scratch = 0usize;
    for &row_nlon in pl.iter().take(count) {
        let pair = fft.get_or_plan(row_nlon);
        max_r2c_scratch = max_r2c_scratch.max(pair.r2c.get_scratch_len());
        max_c2r_scratch = max_c2r_scratch.max(pair.c2r.get_scratch_len());
        plans.push(pair);
    }
    ReducedRowPlans {
        plans,
        max_r2c_scratch,
        max_c2r_scratch,
    }
}

/// Single-precision basis and FFT plans (built lazily from `pl`).
impl TypedReducedBasis for f32 {
    #[inline]
    fn get_basis(engine: &ReducedEngine) -> Result<&ReducedRowBasis<Self>, String> {
        engine
            .basis_f32
            .get_or_init(|| ReducedRowBasis::<f32>::new(&engine.pl))
            .as_ref()
            .map_err(Clone::clone)
    }

    #[inline]
    fn get_row_plans(engine: &ReducedEngine) -> &ReducedRowPlans<Self> {
        engine
            .plans_f32
            .get_or_init(|| build_row_plans(&engine.pl, engine.symmetric_pl, &engine.fft_f32))
    }
}

/// Double-precision basis and FFT plans (built lazily from `pl`).
impl TypedReducedBasis for f64 {
    #[inline]
    fn get_basis(engine: &ReducedEngine) -> Result<&ReducedRowBasis<Self>, String> {
        engine
            .basis_f64
            .get_or_init(|| ReducedRowBasis::<f64>::new(&engine.pl))
            .as_ref()
            .map_err(Clone::clone)
    }

    #[inline]
    fn get_row_plans(engine: &ReducedEngine) -> &ReducedRowPlans<Self> {
        engine
            .plans_f64
            .get_or_init(|| build_row_plans(&engine.pl, engine.symmetric_pl, &engine.fft_f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_asymmetric_odd_nlat_scalar_and_vector_roundtrip() {
        let pl = vec![16, 20, 24, 22, 18];
        let engine = ReducedEngine::new(pl, 6.3712e6, "stored".to_string()).unwrap();
        let ntrunc = 3;
        let nmdim = nmdim_from_ntrunc(ntrunc);

        let mut spec = Array2::from_elem((1, nmdim), Complex::new(0.0_f64, 0.0));
        spec[[0, 0]] = Complex::new(1.5, 0.0);
        spec[[0, 1]] = Complex::new(-0.7, 0.0);
        spec[[0, 2]] = Complex::new(0.4, 0.0);
        spec[[0, 5]] = Complex::new(0.3, -0.2);

        let mut grid = vec![0.0_f64; engine.npoints];
        engine
            .spectogrd(&spec.view(), &mut grid, ntrunc, false)
            .unwrap();

        let grid_v = Array2::from_shape_vec((1, engine.npoints), grid.clone()).unwrap();
        let mut spec_back = vec![Complex::new(0.0_f64, 0.0); nmdim];
        engine
            .grdtospec(&grid_v.view(), &mut spec_back, ntrunc, false)
            .unwrap();
        for i in 0..nmdim {
            assert!((spec[[0, i]] - spec_back[i]).norm() < 1e-12);
        }

        let mut vrt = spec.clone();
        let mut div = spec.clone();
        vrt[[0, 0]] = Complex::new(0.0, 0.0);
        div[[0, 0]] = Complex::new(0.0, 0.0);
        let mut u = vec![0.0_f64; engine.npoints];
        let mut v = vec![0.0_f64; engine.npoints];
        engine
            .getuv(&vrt.view(), &div.view(), &mut u, &mut v, ntrunc, false)
            .unwrap();
        let uv = Array2::from_shape_vec((1, engine.npoints), u).unwrap();
        let vv = Array2::from_shape_vec((1, engine.npoints), v).unwrap();
        let mut vrt_b = vec![Complex::new(0.0_f64, 0.0); nmdim];
        let mut div_b = vec![Complex::new(0.0_f64, 0.0); nmdim];
        engine
            .getvrtdivspec(
                &uv.view(),
                &vv.view(),
                Some(&mut vrt_b),
                Some(&mut div_b),
                ntrunc,
                false,
                VectorMode::VrtDiv,
            )
            .unwrap();
        for i in 0..nmdim {
            assert!((vrt[[0, i]] - vrt_b[i]).norm() < 1e-12);
            assert!((div[[0, i]] - div_b[i]).norm() < 1e-12);
        }
    }

    #[test]
    fn test_reduced_engine_new_rejects_pl_overflow_and_oversized_grids() {
        let overflow_pl = vec![4, usize::MAX, 4];
        let err = ReducedEngine::new(overflow_pl, 6.3712e6, "computed".to_string())
            .err()
            .expect("expected overflow error");
        assert!(err.contains("overflow"), "unexpected error: {err}");

        let large_pl = vec![1usize << 62; 4];
        let err = ReducedEngine::new(large_pl, 6.3712e6, "computed".to_string())
            .err()
            .expect("expected oversized grid error");
        assert!(err.contains("exceeds maximum"), "unexpected error: {err}");

        let oversized_pl = vec![MAX_REDUCED_NPOINTS / 2 + 1; 3];
        let err = ReducedEngine::new(oversized_pl, 6.3712e6, "computed".to_string())
            .err()
            .expect("expected oversized grid error");
        assert!(err.contains("exceeds maximum"), "unexpected error: {err}");

        let too_many_rows = vec![4usize; MAX_REDUCED_NLAT + 1];
        let err = ReducedEngine::new(too_many_rows, 6.3712e6, "computed".to_string())
            .err()
            .expect("expected error for excessive nlat");
        assert!(err.contains("at most"), "unexpected error: {err}");
    }

    #[test]
    fn test_reduced_o320_f64_getuv_tile_size_and_scratch_accounting() {
        use crate::engine::{MAX_ANALYSIS_SCRATCH_BYTES, MAX_SYNTHESIS_SCRATCH_BYTES};

        // O320 octahedral reduced Gaussian grid: 640 latitudes, pl[j] = 20 + 4*j mirrored.
        let mut pl = Vec::with_capacity(640);
        for j in 0..320 {
            pl.push(20 + 4 * j);
        }
        for j in (0..320).rev() {
            pl.push(20 + 4 * j);
        }
        let npoints: usize = pl.iter().sum();
        assert_eq!(npoints, 421_120);

        let imid = 320usize;
        let imm1 = 320usize;
        let mmax_639 = 640usize;
        let elem_bytes = std::mem::size_of::<f64>();
        let nt = 16usize;

        // Accurate getuv per_field_bytes at O320 T639 f64 is 25.00 MiB (sp_e, sp_o, sdp_e, sdp_o).
        let getuv_bytes =
            reduced_vector_synthesis_per_field_bytes(mmax_639, imid, imm1, 4, 1, elem_bytes);
        assert_eq!(getuv_bytes, 25 * 1024 * 1024);
        let max_tile = compute_tile_size_with_budget(getuv_bytes, nt, MAX_SYNTHESIS_SCRATCH_BYTES);
        assert!(
            max_tile >= 8,
            "expected ReducedEngine::getuv at O320 f64 to select max_tile >= 8, got {max_tile}"
        );

        // Verify the old overcounted formula including caller-owned 2 * npoints collapsed to 1 under 64 MiB.
        let old_getuv_bytes = (2 * npoints + 4 * mmax_639 * imid * 2) * elem_bytes * 2;
        assert_eq!(
            compute_tile_size_with_budget(old_getuv_bytes, nt, MAX_ANALYSIS_SCRATCH_BYTES),
            1
        );

        // Verify getgrad_batch single (12.50 MiB) and paired (25.00 MiB) at O320 T639 f64.
        let grad_single =
            reduced_vector_synthesis_per_field_bytes(mmax_639, imid, imm1, 2, 1, elem_bytes);
        let grad_pair =
            reduced_vector_synthesis_per_field_bytes(mmax_639, imid, imm1, 2, 2, elem_bytes);
        assert_eq!(grad_single, 13_107_200);
        assert_eq!(grad_pair, 26_214_400);
        assert!(compute_tile_size_with_budget(grad_single, nt, MAX_SYNTHESIS_SCRATCH_BYTES) >= 16);
        assert!(compute_tile_size_with_budget(grad_pair, nt, MAX_SYNTHESIS_SCRATCH_BYTES) >= 8);
    }

    #[test]
    fn test_reduced_analysis_tile_scratch_within_64mib_across_resolutions() {
        use crate::engine::MAX_SCRATCH_BYTES;

        for ntrunc in [127usize, 255, 511] {
            let nlat = ntrunc + 1;
            let imid = (nlat + 1) / 2;
            let imm1 = nlat / 2;
            let mmax = ntrunc + 1;
            let nmdim = nmdim_from_ntrunc(ntrunc);
            for elem_bytes in [std::mem::size_of::<f32>(), std::mem::size_of::<f64>()] {
                for nt in [1usize, 8, 32] {
                    // Scalar analysis (grdtospec): f_even, f_odd, spec_tri, fft_e_ki, fft_o_ki
                    let scalar_pfb =
                        scalar_analysis_per_field_bytes(mmax, imid, imm1, nmdim, elem_bytes);
                    let scalar_tile =
                        compute_tile_size_with_budget(scalar_pfb, nt, MAX_SCRATCH_BYTES);
                    let s_cols = 2 * scalar_tile;
                    let s_bytes = (mmax * padded_stride(imid * s_cols)
                        + mmax * padded_stride(imm1 * s_cols)
                        + nmdim * s_cols
                        + 2 * scalar_tile * (imid + imm1) * mmax)
                        * elem_bytes;
                    assert!(
                        s_bytes <= MAX_SCRATCH_BYTES,
                        "grdtospec T{ntrunc} nt={nt} elem={elem_bytes}: {s_bytes} > {MAX_SCRATCH_BYTES}"
                    );

                    // Vector analysis (getvrtdivspec VrtDiv): 4 RHS + spec_tri + 4 complex FFT buffers
                    let col_mult = 4usize;
                    let vec_pfb = vector_analysis_per_field_bytes(
                        mmax, imid, imm1, nmdim, col_mult, elem_bytes,
                    );
                    let vec_tile = compute_tile_size_with_budget(vec_pfb, nt, MAX_SCRATCH_BYTES);
                    let v_cols = col_mult * vec_tile;
                    let v_bytes = (2 * mmax * padded_stride(imid * v_cols)
                        + 2 * mmax * padded_stride(imm1 * v_cols)
                        + nmdim * v_cols
                        + 4 * vec_tile * (imid + imm1) * mmax)
                        * elem_bytes;
                    assert!(
                        v_bytes <= MAX_SCRATCH_BYTES,
                        "getvrtdivspec T{ntrunc} nt={nt} elem={elem_bytes}: {v_bytes} > {MAX_SCRATCH_BYTES}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_reduced_dirty_output_buffers_symmetric_and_asymmetric() {
        let sentinel = Complex::new(123.0_f64, -456.0_f64);
        for pl in [vec![16, 20, 24, 20, 16], vec![16, 20, 24, 22, 18]] {
            let engine = ReducedEngine::new(pl, 6.3712e6, "stored".to_string()).expect("engine");
            let ntrunc = engine.nlat - 1;
            let nmdim = nmdim_from_ntrunc(ntrunc);
            let nt = 2usize;
            let u: Vec<f64> = (0..nt * engine.npoints)
                .map(|i| ((i as f64) * 0.29).sin())
                .collect();
            let v: Vec<f64> = (0..nt * engine.npoints)
                .map(|i| ((i as f64) * 0.41).cos())
                .collect();
            let u_view = ndarray::ArrayView2::from_shape((nt, engine.npoints), &u).expect("u view");
            let v_view = ndarray::ArrayView2::from_shape((nt, engine.npoints), &v).expect("v view");

            let mut clean_s = vec![Complex::new(0.0_f64, 0.0); nt * nmdim];
            let mut dirty_s = vec![sentinel; nt * nmdim];
            engine
                .grdtospec(&u_view, &mut clean_s, ntrunc, false)
                .expect("clean");
            engine
                .grdtospec(&u_view, &mut dirty_s, ntrunc, false)
                .expect("dirty");
            assert_eq!(dirty_s, clean_s);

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
                .expect("clean vec");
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
                .expect("dirty vec");
            assert_eq!(dirty_v, clean_v);
            assert_eq!(dirty_d, clean_d);
        }
    }
}
