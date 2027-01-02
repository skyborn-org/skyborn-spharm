//! Reduced Gaussian grid basis tables parameterized by latitude row lengths `pl`.
//! Derived from NCAR SPHEREPACK 3.2 (J. Adams and P. Swarztrauber), see LICENSE.spherepack.
//!
//! Fortran reference: `reduced_gaussian_scalar.f90` (Fortran 90 file for packed reduced Gaussian grids):
//! `reduced_gaussian_legendre_basis`, `reduced_gaussian_legendre_derivative_from_basis` and
//! `reduced_gaussian_legendre_derivative_basis`. In the Fortran code a reduced Gaussian grid is a packed
//! array with `pl(j)` longitudes on latitude circle `j` (north to south), `offsets(j+1) = offsets(j) +
//! pl(j)` and `ngptot = sum(pl)`; the transforms replace the rectangular longitude FFT by one FFT per row
//! and need the Legendre basis `basis(nlat, nmdim)` with `nmdim = (ntrunc+1)(ntrunc+2)/2`.
//!
//! Spectral packing: `nm = m * (2*ntrunc - m + 3) / 2 + n - m + 1` in Fortran (1-based), `m`-major,
//! `n = m..ntrunc` inside.
//!
//! Difference from Fortran:
//! - The Fortran basis holds all `nlat` rows. The southern rows are copies of the northern rows with
//!   the parity sign `(-1)^(n-m)` (`basis(js, nm) = parity * value`, `js = nlat - i + 1`). The Rust
//!   tables store only the northern rows (`imid = (nlat + 1) / 2`), split by the parity of `n - m` into
//!   an equatorially even table and an equatorially odd table (the latter needs only `nlat / 2`
//!   rows, since an odd function vanishes at the equator).
//! - The Fortran basis comes from `legin` using the workspace of `shagsp`; here values are built
//!   in `f64` in parallel across zonal wavenumbers `m` via [`FixedMState`] and narrowed to `T` when
//!   stored.
//! - The derivative basis is computed in `f64` from unrounded `f64` values (either directly from the
//!   cached `f64` scalar tables or via [`FixedMState`] for `f32`); Fortran computes it from the
//!   already rounded single precision basis.
//! - Fortran rebuilds the basis (and the FFT `wsave` tables, deliberately without any process-wide cache)
//!   on every call; here a single growing max-truncation basis is cached behind an `RwLock` + build
//!   `Mutex`, so lower-truncation requests slice directly from the cached tables and derivative tables
//!   attach incrementally without rebuilding cached scalar tables. No FFT tables or workspace arrays
//!   exist in this module.

use std::sync::{Arc, Mutex, RwLock};

use rayon::prelude::*;

use crate::alloc::{try_vec_with_capacity, MAX_GAUSSIAN_NLAT, MAX_REDUCED_NPOINTS};
use crate::gauss::gaussian_colats_wts;
use crate::otf::{FixedMState, GeometryTrig};
use crate::tables::{store_row_slice, ParityTable};
use crate::SpharmFloat;

/// Parity-split associated Legendre basis and $\theta$-derivative basis for a reduced Gaussian grid
/// up to spectral truncation `ntrunc`.
///
/// Both `p_*` and `dp_*` are categorized by `(n - m)` degree parity:
/// - `p_even`: $\bar{P}_n^m$ for `n - m` even (`stride = imid`, equatorially even).
/// - `p_odd`: $\bar{P}_n^m$ for `n - m` odd (`stride = imm1`, equatorially odd).
/// - `dp_even`: $d\bar{P}_n^m/d\theta$ for `n - m` even (`stride = imm1`, equatorially odd).
/// - `dp_odd`: $d\bar{P}_n^m/d\theta$ for `n - m` odd (`stride = imid`, equatorially even).
///
/// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_legendre_basis and
/// reduced_gaussian_legendre_derivative_basis (full-sphere `basis` and `dbasis` arrays there).
///
/// Difference from Fortran: only northern-hemisphere rows are stored, split by `n - m` parity (see the
/// module documentation); the southern rows follow from the symmetry with sign `(-1)^(n-m)` for `P` and
/// the opposite sign for the derivative. Scalar and derivative tables are independently reference-counted
/// (`Arc`) so derivative tables can attach incrementally without copying cached scalar tables.
#[derive(Debug, Clone)]
pub struct ReducedBasisData<T> {
    /// Maximum spectral truncation (`ntrunc` in Fortran) for which the tables were built.
    pub ntrunc: usize,
    /// Table of $\bar{P}_n^m$ for even `n - m`.
    pub p_even: Arc<ParityTable<T>>,
    /// Table of $\bar{P}_n^m$ for odd `n - m`.
    pub p_odd: Arc<ParityTable<T>>,
    /// Table of $d\bar{P}_n^m/d\theta$ for even `n - m`; `None` unless the derivative basis was requested (`ensure_dbasis`).
    pub dp_even: Option<Arc<ParityTable<T>>>,
    /// Table of $d\bar{P}_n^m/d\theta$ for odd `n - m`; `None` unless the derivative basis was requested (`ensure_dbasis`).
    pub dp_odd: Option<Arc<ParityTable<T>>>,
}

impl<T> ReducedBasisData<T> {
    /// Total heap bytes allocated by all populated tables in this basis set.
    pub fn bytes_allocated(&self) -> usize {
        self.p_even.bytes_allocated()
            + self.p_odd.bytes_allocated()
            + self.dp_even.as_ref().map_or(0, |t| t.bytes_allocated())
            + self.dp_odd.as_ref().map_or(0, |t| t.bytes_allocated())
    }
}

/// Reduced Gaussian grid metadata, Gaussian geometry, and lazy growing max-truncation parity basis cache.
///
/// Fortran: reduced_gaussian_scalar.f90, the bookkeeping at the start of `reduced_gaussian_grdtospec` and
/// `reduced_gaussian_spectogrd` (`offsets`, `total`, `max_nlon`, `pair_count`, `half_nlat`,
/// `symmetric_pl`) together with `gaqd` for the Gaussian geometry.
///
/// Difference from Fortran: this struct is built once and reused, and the basis cache lives inside it.
#[derive(Debug)]
pub struct ReducedRowBasis<T: SpharmFloat> {
    /// Number of longitudes on each latitude circle, north to south (Fortran `pl(nlat)`).
    pub pl: Vec<usize>,
    /// Start offset of each row in the packed grid, length `nlat + 1`, `offsets[0] = 0` and `offsets[nlat] = npoints` (Fortran `offsets(nlat+1)`, with `offsets(1) = 0`).
    pub offsets: Vec<usize>,
    /// Number of latitude circles (Fortran `nlat`).
    pub nlat: usize,
    /// Total number of grid points, `sum(pl)` (Fortran `total` / `ngptot`).
    pub npoints: usize,
    /// Number of northern rows including the equator for odd `nlat`, `(nlat + 1) / 2` (Fortran `late` / `half_nlat`).
    pub imid: usize,
    /// Number of rows strictly north of the equator, `nlat / 2` (equal to `pair_count`).
    pub imm1: usize,
    /// Number of north-south row pairs, `nlat / 2` (Fortran `pair_count`).
    pub pair_count: usize,
    /// `true` if `pl[j] == pl[nlat - 1 - j]` for all pairs (Fortran `symmetric_pl`); this enables the pairwise north-south treatment in the transforms.
    pub symmetric_pl: bool,
    /// Largest entry of `pl` (Fortran `max_nlon`).
    pub max_nlon: usize,
    /// Full-sphere Gaussian colatitudes in radians (`0..pi`, length `nlat`).
    pub colats_rad: Vec<f64>,
    /// Full-sphere Gaussian quadrature weights in `f64` (sum = `2.0`, length `nlat`).
    pub weights_f64: Vec<f64>,
    /// Full-sphere Gaussian quadrature weights cast to `T` (length `nlat`).
    pub weights: Vec<T>,
    /// Full-sphere $\sin\theta_j$ in `f64` (length `nlat`).
    pub sin_theta_f64: Vec<f64>,
    /// Full-sphere $\sin\theta_j$ cast to `T` (length `nlat`).
    pub sin_theta: Vec<T>,
    /// Precomputed northern-hemisphere trigonometric arrays and sectorial seed constants for parallel fixed-`m` recurrences.
    pub geom: GeometryTrig,
    /// Lazily built single growing max-truncation basis cache. No Fortran counterpart (Fortran recomputes the basis on each call).
    cache: RwLock<Option<Arc<ReducedBasisData<T>>>>,
    /// Serializes cache growth and incremental derivative attachment so concurrent callers do not duplicate builds.
    build_lock: Mutex<()>,
}

/// Construction, validation and lazy basis computation for a reduced Gaussian grid.
impl<T: SpharmFloat> ReducedRowBasis<T> {
    /// Construct a reduced Gaussian row basis for latitude circle counts `pl` (north-to-south).
    ///
    /// Parameters: `pl`, the number of longitudes on each latitude circle, north to south.
    ///
    /// Returns the row bookkeeping, the Gaussian colatitudes and weights (via `gaqd`, i.e.
    /// [`gaussian_colats_wts`]) and $\sin\theta$ for each row, with an empty basis cache.
    ///
    /// Errors: `Err` if `pl` has fewer than 3 rows (Fortran `ierror = 1` for `nlat < 3`) or if any
    /// `pl[j] < 1` (Fortran `reduced_gaussian_build_fft_wsave`: `ierror = 1` for `pl(j) < 1`), and any
    /// error of [`gaussian_colats_wts`].
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / bookkeeping at the top of `reduced_gaussian_grdtospec`
    pub fn new(pl: &[usize]) -> Result<Self, String> {
        let nlat = pl.len();
        if nlat < 3 {
            return Err(format!("pl must contain at least 3 rows, got {nlat}"));
        }
        if nlat > MAX_GAUSSIAN_NLAT {
            return Err(format!(
                "pl must contain at most {MAX_GAUSSIAN_NLAT} rows, got {nlat}"
            ));
        }
        let offsets_cap = nlat
            .checked_add(1)
            .ok_or_else(|| format!("pl length is too large: {nlat}"))?;
        let mut offsets = try_vec_with_capacity(offsets_cap)?;
        offsets.push(0);
        let mut total = 0usize;
        let mut max_nlon = 0usize;
        for (idx, &row_nlon) in pl.iter().enumerate() {
            if row_nlon < 1 {
                return Err(format!("pl[{idx}] must be >= 1, got {row_nlon}"));
            }
            total = total
                .checked_add(row_nlon)
                .ok_or_else(|| "sum(pl) overflowed usize".to_string())?;
            if total > MAX_REDUCED_NPOINTS {
                return Err(format!(
                    "sum(pl) exceeds maximum supported reduced grid size ({MAX_REDUCED_NPOINTS})"
                ));
            }
            if row_nlon > max_nlon {
                max_nlon = row_nlon;
            }
            offsets.push(total);
        }

        // imid = half_nlat, imm1 = pair_count = nlat/2; symmetric_pl compares each northern row with its mirror row (Fortran loop `pl(j) /= pl(nlat - j + 1)`).
        let imid = (nlat + 1) / 2;
        let imm1 = nlat / 2;
        let pair_count = nlat / 2;
        let symmetric_pl = (0..pair_count).all(|j| pl[j] == pl[nlat - 1 - j]);

        // Gaussian geometry: the Fortran derivative routine obtains it by `call gaqd(nlat, theta, weights, ...)`. Weights and sin(theta) are kept in f64 and also narrowed to T.
        let (colats_rad, weights_f64) = gaussian_colats_wts(nlat)?;
        let sin_theta_f64: Vec<f64> = colats_rad.iter().map(|&th| th.sin()).collect();
        let weights: Vec<T> = weights_f64.iter().map(|&w| T::from_f64(w)).collect();
        let sin_theta: Vec<T> = sin_theta_f64.iter().map(|&s| T::from_f64(s)).collect();
        let geom = GeometryTrig::new(nlat, &colats_rad[..imid]);

        Ok(Self {
            pl: pl.to_vec(),
            offsets,
            nlat,
            npoints: total,
            imid,
            imm1,
            pair_count,
            symmetric_pl,
            max_nlon,
            colats_rad,
            weights_f64,
            weights,
            sin_theta_f64,
            sin_theta,
            geom,
            cache: RwLock::new(None),
            build_lock: Mutex::new(()),
        })
    }

    /// Total heap bytes currently allocated by the cached basis tables.
    pub fn cached_table_bytes(&self) -> usize {
        self.cache
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or(0, |b| b.bytes_allocated())
    }

    /// For a symmetric `pl`, return the first northern-hemisphere row index `j in 0..=pair_count`
    /// where `2 * m <= pl[j]` for each `m in 0..=ntrunc` (`pair_count` means no non-equatorial pairs).
    ///
    /// Returns, for each order `m = 0..=ntrunc`, the first northern row that carries order `m`.
    ///
    /// A row with `row_nlon = pl[j]` longitudes only represents orders with `2 * m <= row_nlon`; this is the
    /// Fortran `mlimit = min(ntrunc, row_nlon / 2)` (and the test `2*m < row_nlon` before using the
    /// sine/imaginary slot `2m+1`). The scan stops at the first row satisfying the condition, so the result
    /// is only meaningful when `pl` does not decrease from the pole toward the equator (typical for reduced
    /// Gaussian grids).
    ///
    /// Errors: see [`ReducedRowBasis::validate_ntrunc`].
    ///
    /// No direct Fortran counterpart (the Fortran loops test the condition per row).
    pub fn first_pair_for_m(&self, ntrunc: usize) -> Result<Vec<usize>, String> {
        self.validate_ntrunc(ntrunc)?;
        let mut first = Vec::with_capacity(ntrunc + 1);
        for m in 0..=ntrunc {
            let twom = 2 * m;
            let mut j = 0usize;
            while j < self.pair_count && twom > self.pl[j] {
                j += 1;
            }
            first.push(j);
        }
        Ok(first)
    }

    /// For each `m in 0..=ntrunc`, return whether the equatorial row (`nlat` odd) has `2 * m <= pl[imid - 1]`.
    ///
    /// Returns, for each `m = 0..=ntrunc`, whether the equatorial row participates (`2 * m <= pl[imid - 1]`).
    /// The equatorial row exists only for odd `nlat` (`imid > pair_count`, Fortran `half_nlat > pair_count`);
    /// for even `nlat` all entries are `false`. In Fortran the equatorial row is handled separately after the
    /// north-south pair loop, with `mlimit = min(ntrunc, row_nlon / 2)`.
    ///
    /// Errors: see [`ReducedRowBasis::validate_ntrunc`].
    ///
    /// No direct Fortran counterpart as a function.
    pub fn center_active(&self, ntrunc: usize) -> Result<Vec<bool>, String> {
        self.validate_ntrunc(ntrunc)?;
        let has_equator = self.imid > self.pair_count;
        let eq_nlon = if has_equator {
            self.pl[self.imid - 1]
        } else {
            0
        };
        Ok((0..=ntrunc)
            .map(|m| has_equator && 2 * m <= eq_nlon)
            .collect())
    }

    /// Checks `ntrunc <= nlat - 1`. Fortran: `ierror = 2` if `ntrunc < 0 .or. ntrunc > nlat - 1`; the
    /// negative case cannot occur for `usize`.
    #[inline]
    pub fn validate_ntrunc(&self, ntrunc: usize) -> Result<(), String> {
        if ntrunc >= self.nlat {
            return Err(format!(
                "ntrunc must be <= nlat - 1 ({}), got {ntrunc}",
                self.nlat - 1
            ));
        }
        Ok(())
    }

    /// Lazily compute/fetch parity-split $\bar{P}_n^m$ basis covering at least `ntrunc`.
    ///
    /// Returns the cached parity-split basis immediately when the cached truncation is already
    /// `>= ntrunc`; otherwise grows the cache in parallel across zonal wavenumbers `m`.
    /// Errors: see [`ReducedRowBasis::validate_ntrunc`].
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_legendre_basis
    ///
    /// Difference from Fortran: cached as a single growing max-truncation table and stored only for
    /// the northern rows (see the module documentation).
    pub fn ensure_basis(&self, ntrunc: usize) -> Result<Arc<ReducedBasisData<T>>, String> {
        self.validate_ntrunc(ntrunc)?;
        {
            let guard = self
                .cache
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(ref existing) = *guard {
                if existing.ntrunc >= ntrunc {
                    return Ok(Arc::clone(existing));
                }
            }
        }

        let _build_guard = self
            .build_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let target = {
            let guard = self
                .cache
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match *guard {
                Some(ref existing) if existing.ntrunc >= ntrunc => {
                    return Ok(Arc::clone(existing));
                }
                Some(ref existing) => ntrunc
                    .max(existing.ntrunc.saturating_mul(2))
                    .min(self.nlat - 1),
                None => ntrunc,
            }
        };

        let built = Arc::new(self.build_scalar_basis(target));
        let mut wguard = self
            .cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *wguard = Some(Arc::clone(&built));
        Ok(built)
    }

    /// Lazily compute/fetch parity-split $\bar{P}_n^m$ AND $d\bar{P}_n^m/d\theta$ basis covering at
    /// least `ntrunc`.
    ///
    /// If the cached scalar basis already covers `ntrunc` without derivative tables, attaches
    /// `dp_even` and `dp_odd` incrementally in parallel without rebuilding or copying `p_even` and
    /// `p_odd`. If no basis exists or the cached truncation is smaller than `ntrunc`, builds both
    /// scalar and derivative tables in a single parallel pass over `m`.
    /// Errors: see [`ReducedRowBasis::validate_ntrunc`].
    ///
    /// Fortran: reduced_gaussian_scalar.f90 / reduced_gaussian_legendre_derivative_basis (builds the basis,
    /// then calls `reduced_gaussian_legendre_derivative_from_basis`).
    pub fn ensure_dbasis(&self, ntrunc: usize) -> Result<Arc<ReducedBasisData<T>>, String> {
        self.validate_ntrunc(ntrunc)?;
        {
            let guard = self
                .cache
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(ref existing) = *guard {
                if existing.ntrunc >= ntrunc
                    && existing.dp_even.is_some()
                    && existing.dp_odd.is_some()
                {
                    return Ok(Arc::clone(existing));
                }
            }
        }

        let _build_guard = self
            .build_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let existing_opt = {
            let guard = self
                .cache
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.as_ref().map(Arc::clone)
        };

        let built = match existing_opt {
            Some(existing)
                if existing.ntrunc >= ntrunc
                    && existing.dp_even.is_some()
                    && existing.dp_odd.is_some() =>
            {
                return Ok(existing);
            }
            Some(existing) if existing.ntrunc >= ntrunc => {
                // Attach derivative tables incrementally without rebuilding or copying scalar tables.
                let target = existing.ntrunc;
                let (dp_even, dp_odd) = if T::IS_F64 {
                    self.build_deriv_from_scalar(target, &existing.p_even, &existing.p_odd)
                } else {
                    self.build_deriv_otf(target)
                };
                Arc::new(ReducedBasisData {
                    ntrunc: target,
                    p_even: Arc::clone(&existing.p_even),
                    p_odd: Arc::clone(&existing.p_odd),
                    dp_even: Some(Arc::new(dp_even)),
                    dp_odd: Some(Arc::new(dp_odd)),
                })
            }
            Some(existing) => {
                let target = ntrunc
                    .max(existing.ntrunc.saturating_mul(2))
                    .min(self.nlat - 1);
                Arc::new(self.build_full_basis(target))
            }
            None => Arc::new(self.build_full_basis(ntrunc)),
        };

        let mut wguard = self
            .cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *wguard = Some(Arc::clone(&built));
        Ok(built)
    }

    /// Build scalar parity tables (`p_even`, `p_odd`) up to `target` in parallel across `m`.
    fn build_scalar_basis(&self, target: usize) -> ReducedBasisData<T> {
        let n_dim = target + 1;
        let mmax = target + 1;
        let imid = self.imid;
        let imm1 = self.imm1;

        let mut p_even = ParityTable::allocate_zero(n_dim, mmax, imid, true);
        let mut p_odd = ParityTable::allocate_zero(n_dim, mmax, imm1, false);

        {
            let even_blocks = p_even.split_m_blocks_mut();
            let odd_blocks = p_odd.split_m_blocks_mut();
            even_blocks
                .into_par_iter()
                .zip(odd_blocks.into_par_iter())
                .for_each_init(
                    || (FixedMState::new(imid), vec![0.0_f64; imid]),
                    |(state, p_row), ((m, _, pe_blk), (_, _, po_blk))| {
                        state.init_strip(&self.geom, m, 0, imid);
                        for n in m..=target {
                            if n > m {
                                state.step_to_next(&self.geom, m, n);
                            }
                            state.emit_p_into(p_row);
                            let local_row = (n - m) / 2;
                            if (n - m) % 2 == 0 {
                                store_row_slice(pe_blk, local_row, imid, p_row);
                            } else {
                                store_row_slice(po_blk, local_row, imm1, p_row);
                            }
                        }
                    },
                );
        }

        ReducedBasisData {
            ntrunc: target,
            p_even: Arc::new(p_even),
            p_odd: Arc::new(p_odd),
            dp_even: None,
            dp_odd: None,
        }
    }

    /// Build both scalar (`p_even`, `p_odd`) and derivative (`dp_even`, `dp_odd`) parity tables
    /// up to `target` in one parallel pass over `m`.
    fn build_full_basis(&self, target: usize) -> ReducedBasisData<T> {
        let n_dim = target + 1;
        let mmax = target + 1;
        let imid = self.imid;
        let imm1 = self.imm1;

        let mut p_even = ParityTable::allocate_zero(n_dim, mmax, imid, true);
        let mut p_odd = ParityTable::allocate_zero(n_dim, mmax, imm1, false);
        let mut dp_even = ParityTable::allocate_zero(n_dim, mmax, imm1, true);
        let mut dp_odd = ParityTable::allocate_zero(n_dim, mmax, imid, false);

        {
            let pe_blocks = p_even.split_m_blocks_mut();
            let po_blocks = p_odd.split_m_blocks_mut();
            let dpe_blocks = dp_even.split_m_blocks_mut();
            let dpo_blocks = dp_odd.split_m_blocks_mut();

            pe_blocks
                .into_par_iter()
                .zip(po_blocks.into_par_iter())
                .zip(dpe_blocks.into_par_iter())
                .zip(dpo_blocks.into_par_iter())
                .for_each_init(
                    || {
                        (
                            FixedMState::new(imid),
                            vec![0.0_f64; imid],
                            vec![0.0_f64; imid],
                        )
                    },
                    |(state, p_row, dp_row),
                     ((((m, _, pe_blk), (_, _, po_blk)), (_, _, dpe_blk)), (_, _, dpo_blk))| {
                        state.init_strip(&self.geom, m, 0, imid);
                        for n in m..=target {
                            if n > m {
                                state.step_to_next(&self.geom, m, n);
                            }
                            state.emit_p_into(p_row);
                            let local_row = (n - m) / 2;
                            if (n - m) % 2 == 0 {
                                store_row_slice(pe_blk, local_row, imid, p_row);
                                if n >= 1 {
                                    state.emit_dp_into(&self.geom, m, n, dp_row);
                                    store_row_slice(dpe_blk, local_row, imm1, dp_row);
                                }
                            } else {
                                store_row_slice(po_blk, local_row, imm1, p_row);
                                if n >= 1 {
                                    state.emit_dp_into(&self.geom, m, n, dp_row);
                                    store_row_slice(dpo_blk, local_row, imid, dp_row);
                                }
                            }
                        }
                    },
                );
        }

        ReducedBasisData {
            ntrunc: target,
            p_even: Arc::new(p_even),
            p_odd: Arc::new(p_odd),
            dp_even: Some(Arc::new(dp_even)),
            dp_odd: Some(Arc::new(dp_odd)),
        }
    }

    /// Compute derivative tables (`dp_even`, `dp_odd`) directly from cached `f64` scalar tables
    /// in parallel across `m`.
    ///
    /// Derivative relation (Fortran `reduced_gaussian_legendre_derivative_from_basis`):
    /// $$\frac{d\bar{P}_n^m}{d\theta} = \frac{n\cos\theta\,\bar{P}_n^m
    /// - c_{nm}\,\bar{P}_{n-1}^m}{\sin\theta}, \quad
    /// c_{nm} = \sqrt{\frac{(2n+1)(n^2-m^2)}{2n-1}},$$
    /// where the second term is absent for `n == m`.
    fn build_deriv_from_scalar(
        &self,
        target: usize,
        p_even: &ParityTable<T>,
        p_odd: &ParityTable<T>,
    ) -> (ParityTable<T>, ParityTable<T>) {
        let n_dim = target + 1;
        let mmax = target + 1;
        let imid = self.imid;
        let imm1 = self.imm1;

        let mut dp_even = ParityTable::allocate_zero(n_dim, mmax, imm1, true);
        let mut dp_odd = ParityTable::allocate_zero(n_dim, mmax, imid, false);

        {
            let dpe_blocks = dp_even.split_m_blocks_mut();
            let dpo_blocks = dp_odd.split_m_blocks_mut();
            let cos_th = &self.geom.cos_th;
            let inv_sin_th = &self.geom.inv_sin_th;
            let cot_th = &self.geom.cot_th;

            dpe_blocks
                .into_par_iter()
                .zip(dpo_blocks.into_par_iter())
                .for_each(|((m, _, dpe_blk), (_, _, dpo_blk))| {
                    let pe_blk = p_even.block_for_m(m, target);
                    let po_blk = p_odd.block_for_m(m, target);
                    let mf = m as f64;
                    let n_start = m.max(1);

                    for n in n_start..=target {
                        let nf = n as f64;
                        let local_row = (n - m) / 2;
                        if (n - m) % 2 == 0 {
                            let pe_row = &pe_blk[local_row * imid..(local_row + 1) * imid];
                            let dst = &mut dpe_blk[local_row * imm1..(local_row + 1) * imm1];
                            if n == m {
                                for i in 0..imm1 {
                                    dst[i] = T::from_basis_f64(nf * cot_th[i] * pe_row[i].to_f64());
                                }
                            } else {
                                let coeff = (((2.0 * nf + 1.0) * (nf - mf) * (nf + mf))
                                    / (2.0 * nf - 1.0))
                                    .sqrt();
                                let po_prev = &po_blk[(local_row - 1) * imm1..local_row * imm1];
                                for i in 0..imm1 {
                                    let val = (nf * cos_th[i])
                                        .mul_add(pe_row[i].to_f64(), -coeff * po_prev[i].to_f64())
                                        * inv_sin_th[i];
                                    dst[i] = T::from_basis_f64(val);
                                }
                            }
                        } else {
                            let coeff = (((2.0 * nf + 1.0) * (nf - mf) * (nf + mf))
                                / (2.0 * nf - 1.0))
                                .sqrt();
                            let po_row = &po_blk[local_row * imm1..(local_row + 1) * imm1];
                            let pe_prev = &pe_blk[local_row * imid..(local_row + 1) * imid];
                            let dst = &mut dpo_blk[local_row * imid..(local_row + 1) * imid];
                            for i in 0..imm1 {
                                let val = (nf * cos_th[i])
                                    .mul_add(po_row[i].to_f64(), -coeff * pe_prev[i].to_f64())
                                    * inv_sin_th[i];
                                dst[i] = T::from_basis_f64(val);
                            }
                            if imid > imm1 {
                                // At the equator (nlat odd), odd-parity P_n^m vanishes so only the
                                // -c_{nm} * P_{n-1}^m / sin(theta) term contributes.
                                dst[imm1] = T::from_basis_f64(
                                    -coeff * pe_prev[imm1].to_f64() * inv_sin_th[imm1],
                                );
                            }
                        }
                    }
                });
        }

        (dp_even, dp_odd)
    }

    /// Compute derivative tables (`dp_even`, `dp_odd`) in `f64` via `FixedMState` in parallel
    /// across `m`, used for `f32` storage to preserve full `f64` derivative precision.
    fn build_deriv_otf(&self, target: usize) -> (ParityTable<T>, ParityTable<T>) {
        let n_dim = target + 1;
        let mmax = target + 1;
        let imid = self.imid;
        let imm1 = self.imm1;

        let mut dp_even = ParityTable::allocate_zero(n_dim, mmax, imm1, true);
        let mut dp_odd = ParityTable::allocate_zero(n_dim, mmax, imid, false);

        {
            let dpe_blocks = dp_even.split_m_blocks_mut();
            let dpo_blocks = dp_odd.split_m_blocks_mut();

            dpe_blocks
                .into_par_iter()
                .zip(dpo_blocks.into_par_iter())
                .for_each_init(
                    || (FixedMState::new(imid), vec![0.0_f64; imid]),
                    |(state, dp_row), ((m, _, dpe_blk), (_, _, dpo_blk))| {
                        state.init_strip(&self.geom, m, 0, imid);
                        for n in m..=target {
                            if n > m {
                                state.step_to_next(&self.geom, m, n);
                            }
                            if n >= 1 {
                                state.emit_dp_into(&self.geom, m, n, dp_row);
                                let local_row = (n - m) / 2;
                                if (n - m) % 2 == 0 {
                                    store_row_slice(dpe_blk, local_row, imm1, dp_row);
                                } else {
                                    store_row_slice(dpo_blk, local_row, imid, dp_row);
                                }
                            }
                        }
                    },
                );
        }

        (dp_even, dp_odd)
    }
}
