//! Equatorial-parity-split scalar and vector harmonic tables for regular and Gaussian grids.
//!
//! Derived from NCAR SPHEREPACK 3.2 (J. Adams and P. Swarztrauber), see LICENSE.spherepack.
//!
//! # Background (SPHEREPACK `shaes`/`shses`/`vhaes`/`vhses`/`shags`/`vhags`, `sphcom.f`)
//!
//! SPHEREPACK precomputes, in its initialisation routines, the colatitude-dependent
//! functions used by spherical harmonic analysis and synthesis: the normalised associated
//! Legendre functions $\bar P_n^m(\theta_i)$ (scalar synthesis), the vector functions
//! $\bar V_n^m$ and $\bar W_n^m$ (vector synthesis), and the analysis kernels $Z_n^m$,
//! $Z_{v,n}^m$, $Z_{w,n}^m$. Because the grid is symmetric about the equator, each function is
//! either even or odd about the equator, so only the northern hemisphere (`imid = (nlat+1)/2`
//! colatitudes) is stored. Even functions need `imid` values, odd functions need
//! `imm1 = nlat/2` values (the equator row is dropped when `nlat` is odd, since odd functions vanish there).
//!
//! Scalar functions $\bar P_n^m$ and $Z_n^m$ are even about the equator when `n - m` is even and odd
//! when `n - m` is odd. For the vector functions, $\bar V_n^m$ is odd when `n - m` is even (even when
//! `n - m` is odd), while $\bar W_n^m$ is even when `n - m` is even, as encoded in [`VectorTables`].
//!
//! Analysis kernels: on a Gaussian grid $Z = w_i \bar P$ (the Gaussian weights `wts(i)` of `gaqd`
//! multiply `pbar` in the Fortran analysis sums of `shags`); on a regular grid they
//! are the Clenshaw-Curtis quadrature functions of `regular_weights.rs`.
//!
//! Regular-grid `ndo` rules (`shaes.f`, `shses.f`, `vhaes.f`, `vhses.f`): the Fortran loops over `np1` stop at
//! `ndo` (scalar) or `ndo1`/`ndo2` (vector), which drops the degree `n = nlat - 1` for the parity
//! combinations in which its function would vanish on every grid node. The Rust tables
//! store zero rows for these entries (see [`ParityTable`] pre-zeroing).
//!
//! # Differences from Fortran
//!
//! - Tables are stored per `m` as parity-split row blocks (`ParityTable`), not as the Fortran
//!   `pmn(imid, ...)`/`zin(imid, nlat, 3)` work arrays packed in `wshaes`, `wvhaes`, ...
//! - No workspace/`wsave` arrays and no `lsave`/`lwork` sizes or `ierror` returns: construction
//!   returns `Result` and tables are initialised lazily (`RwLock` + growth) up to `max_ntrunc`.
//! - `f64` is used internally; stored values are converted to the table scalar type `T`.

use std::f64::consts::PI;
use std::sync::{Arc, Mutex, RwLock};

use rayon::prelude::*;

use crate::gauss::gaussian_colats_wts;
use crate::otf::{FixedMState, GeometryTrig};
use crate::regular_weights::{stream_regular_scalar_z_windowed, stream_regular_vector_zw_windowed};
use crate::SpharmFloat;

/// Grid type supported by `ParityHarmonicTables`.
///
/// Fortran: the `gridtype` choice made by the user between the `*es`/`*ec` (equally spaced,
/// poles included) and `*gs`/`*gc` (Gaussian) SPHEREPACK families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridType {
    /// Equally spaced colatitudes including both poles, $\theta_i = (i-1)\pi/(nlat-1)$ (SPHEREPACK `shaes`, `shses`, `vhaes`, `vhses`).
    Regular,
    /// Gaussian colatitudes and weights from `gaqd` (SPHEREPACK `shags`, `shsgs`, `vhags`, `vhsgs`).
    Gaussian,
}

impl GridType {
    /// Parse `"regular"` or `"gaussian"` (case-insensitive).
    ///
    /// Errors: any other string yields `Err` with the message
    /// `gridtype must be 'regular' or 'gaussian', got '...'`.
    ///
    /// No direct Fortran counterpart (the Fortran API selects the grid by choosing the routine).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "regular" => Ok(Self::Regular),
            "gaussian" => Ok(Self::Gaussian),
            _ => Err(format!(
                "gridtype must be 'regular' or 'gaussian', got '{s}'"
            )),
        }
    }
}

/// Parity-split basis table stored in `m`-major, row-major `(n_deg, stride)` blocks.
///
/// For each zonal wavenumber `m in 0..mmax`, the rows `row_offsets[m]..row_offsets[m + 1]`
/// contain the degrees of one parity (`n - m` even or `n - m` odd) in ascending `n` order,
/// with contiguous northern-hemisphere latitude index `i in 0..stride` (`stride = imid` for
/// equatorially even functions and `stride = imm1` for equatorially odd functions).
///
/// Row `r = row_offsets[m] + (n - m) / 2` holds the degree `n` of the given parity, i.e. `n = m`,
/// `m + 2`, ... for `is_even_nm` and `n = m + 1`, `m + 3`, ... otherwise, up to `n = nlat - 1`.
/// Entries not written by the builders (for example the SPHEREPACK `ndo` exclusions) stay zero.
///
/// Difference from Fortran: SPHEREPACK stores a full `(imid, nlat, 3)` slab per `m` (and a packed
/// triangular index `mn = m*(nlat-1) - m*(m-1)/2 + np1`); here each `m` is a dense,
/// parity-split, C-order block with 0-based `n`.
#[derive(Debug, Clone)]
pub struct ParityTable<T> {
    /// Flat storage of all blocks, `row_offsets[mmax] * stride` values.
    pub data: Vec<T>,
    /// `row_offsets[m]` is the first row of wavenumber `m`; length `mmax + 1` (last entry = total rows).
    pub row_offsets: Vec<usize>,
    /// Number of latitude values per row (`imid` for equatorially even rows, `imm1` for odd rows).
    pub stride: usize,
    /// Number of zonal wavenumbers `m = 0..mmax` stored.
    pub mmax: usize,
    /// Number of colatitudes of the full grid (or `max_degree + 1` for bounded tables).
    pub nlat: usize,
    /// `true` if the rows hold `n - m` even, `false` for `n - m` odd.
    pub is_even_nm: bool,
}

impl<T> ParityTable<T> {
    /// Allocate a zero-filled table, counting rows per `m` (degrees `n = m..nlat-1` of one parity).
    ///
    /// For `is_even_nm` the count is `(n_max - m)/2 + 1` and otherwise `(n_max - m - 1)/2 + 1`
    /// (or 0 when `n_max <= m`), with `n_max = nlat - 1`.
    ///
    /// No direct Fortran counterpart (replaces the packed SPHEREPACK work-array layout).
    pub(crate) fn allocate_zero(nlat: usize, mmax: usize, stride: usize, is_even_nm: bool) -> Self
    where
        T: SpharmFloat,
    {
        let mut row_offsets = Vec::with_capacity(mmax + 1);
        let mut acc = 0usize;
        for m in 0..mmax {
            row_offsets.push(acc);
            let n_max = nlat - 1;
            let count = if is_even_nm {
                if n_max >= m {
                    (n_max - m) / 2 + 1
                } else {
                    0
                }
            } else if n_max > m {
                (n_max - m - 1) / 2 + 1
            } else {
                0
            };
            acc += count;
        }
        row_offsets.push(acc);
        Self {
            data: vec![T::ZERO; acc * stride],
            row_offsets,
            stride,
            mmax,
            nlat,
            is_even_nm,
        }
    }

    /// Number of degree rows for wavenumber `m` up to truncation `ntrunc`.
    ///
    /// Counts only degrees `n <= min(ntrunc, nlat - 1)` of the table's parity; returns 0 when
    /// `m >= mmax` or `ntrunc < m`. No direct Fortran counterpart (Fortran loops `np1 = mp1, ndo, 2`
    /// directly with `ndo` as the truncation).
    #[inline]
    pub fn rows_for_m(&self, m: usize, ntrunc: usize) -> usize {
        if m >= self.mmax || ntrunc < m {
            return 0;
        }
        let n_hi = ntrunc.min(self.nlat - 1);
        let full = self.row_offsets[m + 1] - self.row_offsets[m];
        let count = if self.is_even_nm {
            (n_hi - m) / 2 + 1
        } else if n_hi > m {
            (n_hi - m - 1) / 2 + 1
        } else {
            0
        };
        count.min(full)
    }

    /// Row-major `(rows_for_m(m, ntrunc), stride)` slice for wavenumber `m` truncated at `ntrunc`.
    ///
    /// Returns an empty slice if there are no rows or `stride == 0`. No direct Fortran counterpart.
    #[inline]
    pub fn block_for_m(&self, m: usize, ntrunc: usize) -> &[T] {
        let nrows = self.rows_for_m(m, ntrunc);
        if nrows == 0 || self.stride == 0 {
            return &[];
        }
        let start = self.row_offsets[m] * self.stride;
        &self.data[start..start + nrows * self.stride]
    }

    /// Store `values[..stride]` as the row for `(m, n)`, converting from `f64` to `T`.
    ///
    /// Requires `n - m` to match the table parity (debug-asserted). Local row is `(n - m)/2`.
    /// No direct Fortran counterpart.
    #[inline]
    pub(crate) fn set_row_from_f64(&mut self, m: usize, n: usize, values: &[f64])
    where
        T: SpharmFloat,
    {
        debug_assert!(m < self.mmax && n >= m && n < self.nlat);
        debug_assert_eq!((n - m) % 2 == 0, self.is_even_nm);
        if self.stride == 0 {
            return;
        }
        let local_row = (n - m) / 2;
        let row_idx = self.row_offsets[m] + local_row;
        let dst = &mut self.data[row_idx * self.stride..(row_idx + 1) * self.stride];
        for (d, &v) in dst.iter_mut().zip(values.iter().take(self.stride)) {
            *d = T::from_basis_f64(v);
        }
    }

    /// Total heap bytes allocated by this table's value buffer and row offset index.
    #[inline]
    pub fn bytes_allocated(&self) -> usize {
        self.data.len() * std::mem::size_of::<T>()
            + self.row_offsets.len() * std::mem::size_of::<usize>()
    }

    /// Split `data` into disjoint per-`m` mutable slices `(m, nrows, slice)` for lock-free
    /// parallel population across zonal wavenumbers `0..self.mmax`.
    pub(crate) fn split_m_blocks_mut(&mut self) -> Vec<(usize, usize, &mut [T])> {
        let mut out = Vec::with_capacity(self.mmax);
        let mut rem = self.data.as_mut_slice();
        for m in 0..self.mmax {
            let rows = self.row_offsets[m + 1] - self.row_offsets[m];
            let elems = rows * self.stride;
            let (head, tail) = rem.split_at_mut(elems);
            rem = tail;
            out.push((m, rows, head));
        }
        out
    }
}

/// Parity-split scalar synthesis ($\bar{P}_n^m$) and optional analysis ($Z_n^m$) tables.
///
/// On regular grids, $Z_n^m$ are the Clenshaw-Curtis quadrature functions (`Some(...)`). On
/// Gaussian grids, $Z_n^m = w_i \bar{P}_n^m$ is not materialized (`None`), saving half the memory.
/// Fortran: shaes.f / shses.f / shags.f (scalar tables and `wshaes`, `wshses`, `wshags` packing).
#[derive(Debug, Clone)]
pub struct ScalarTables<T> {
    /// Maximum spherical harmonic degree stored in this table set.
    pub max_ntrunc: usize,
    /// Synthesis $\bar{P}_n^m(\theta_i)$ for $n - m$ even (`stride = imid`).
    pub p_even: ParityTable<T>,
    /// Synthesis $\bar{P}_n^m(\theta_i)$ for $n - m$ odd (`stride = imm1`).
    pub p_odd: ParityTable<T>,
    /// Analysis quadrature kernel $Z_n^m(\theta_i)$ for $n - m$ even (`stride = imid`), `None` on Gaussian grids.
    pub z_even: Option<ParityTable<T>>,
    /// Analysis quadrature kernel $Z_n^m(\theta_i)$ for $n - m$ odd (`stride = imm1`), `None` on Gaussian grids.
    pub z_odd: Option<ParityTable<T>>,
}

impl<T> ScalarTables<T> {
    /// Total heap bytes allocated by all populated tables in this set.
    pub fn bytes_allocated(&self) -> usize {
        self.p_even.bytes_allocated()
            + self.p_odd.bytes_allocated()
            + self.z_even.as_ref().map_or(0, ParityTable::bytes_allocated)
            + self.z_odd.as_ref().map_or(0, ParityTable::bytes_allocated)
    }
}

/// Parity-split vector synthesis ($V_n^m, W_n^m$) and optional analysis ($Z_{v,n}^m, Z_{w,n}^m$) tables.
///
/// Tables are categorized by `(n - m)` parity:
/// - `v_even`, `zv_even` (`n - m` even): equatorially ODD (`stride = imm1`).
/// - `v_odd`, `zv_odd` (`n - m` odd): equatorially EVEN (`stride = imid`).
/// - `w_even`, `zw_even` (`n - m` even): equatorially EVEN (`stride = imid`).
/// - `w_odd`, `zw_odd` (`n - m` odd): equatorially ODD (`stride = imm1`).
///
/// On Gaussian grids `zv_*` and `zw_*` are `None` (weighting uses `weights_nh` directly).
/// SPHEREPACK `ndo1`/`ndo2` rule (`n = nlat - 1` with `m` even) and `n = 0` are pre-zeroed.
///
/// Fortran: the `ndo1`/`ndo2` limits in vhaes.f / vhses.f (also vhags.f): with
/// `mlat = nlat mod 2`, `ndo1 = nlat - 1` if `mlat != 0` (else `nlat`) and `ndo2 = nlat - 1` if
/// `mlat == 0` (else `nlat`). The `zv_*`/`zw_*` tables are the vector analysis kernels
/// (Clenshaw-Curtis on regular grids).
#[derive(Debug, Clone)]
pub struct VectorTables<T> {
    /// Maximum spherical harmonic degree stored in this table set.
    pub max_ntrunc: usize,
    /// $\bar V_n^m$ for $n - m$ even: equatorially odd (`stride = imm1`).
    pub v_even: ParityTable<T>,
    /// $\bar V_n^m$ for $n - m$ odd: equatorially even (`stride = imid`).
    pub v_odd: ParityTable<T>,
    /// $\bar W_n^m$ for $n - m$ even: equatorially even (`stride = imid`).
    pub w_even: ParityTable<T>,
    /// $\bar W_n^m$ for $n - m$ odd: equatorially odd (`stride = imm1`).
    pub w_odd: ParityTable<T>,
    /// Analysis kernel $Z_{v,n}^m$ for $n - m$ even (`stride = imm1`), `None` on Gaussian grids.
    pub zv_even: Option<ParityTable<T>>,
    /// Analysis kernel $Z_{v,n}^m$ for $n - m$ odd (`stride = imid`), `None` on Gaussian grids.
    pub zv_odd: Option<ParityTable<T>>,
    /// Analysis kernel $Z_{w,n}^m$ for $n - m$ even (`stride = imid`), `None` on Gaussian grids.
    pub zw_even: Option<ParityTable<T>>,
    /// Analysis kernel $Z_{w,n}^m$ for $n - m$ odd (`stride = imm1`), `None` on Gaussian grids.
    pub zw_odd: Option<ParityTable<T>>,
}

impl<T> VectorTables<T> {
    /// Total heap bytes allocated by all populated tables in this set.
    pub fn bytes_allocated(&self) -> usize {
        self.v_even.bytes_allocated()
            + self.v_odd.bytes_allocated()
            + self.w_even.bytes_allocated()
            + self.w_odd.bytes_allocated()
            + self
                .zv_even
                .as_ref()
                .map_or(0, ParityTable::bytes_allocated)
            + self.zv_odd.as_ref().map_or(0, ParityTable::bytes_allocated)
            + self
                .zw_even
                .as_ref()
                .map_or(0, ParityTable::bytes_allocated)
            + self.zw_odd.as_ref().map_or(0, ParityTable::bytes_allocated)
    }
}

/// Compute northern-hemisphere $\bar{P}_n^m(\theta_i)$ in `f64` via `dnlfk`/`dnlft` ($m=0,1$)
/// and Schwarztrauber's recurrence ($m \ge 2$), calling `emit(n, m, &pbar_nh)` in ascending `n` order.
/// Keeps only 3 `n`-levels of size `(max_m + 1) * imid` in temporary memory.
///
/// Parameters:
/// - `nlat`: number of colatitudes (not needed by the recurrence, kept for symmetry with callers).
/// - `max_n`: largest degree streamed (`n = 0..=max_n`).
/// - `max_m_plus_1`: number of orders requested (`m = 0..min(max_m_plus_1, max_n + 1)`).
/// - `colats_nh`: northern-hemisphere colatitudes in radians (`imid` values).
/// - `emit(n, m_lim, cur, prev)`: `cur` holds $\bar P_n^m$ for `m = 0..=m_lim`, row-major
///   `(m, i)` with `i < imid`, `m_lim = min(n, m_cap - 1)`; `prev` holds $\bar P_{n-1}^m$ for
///   `m = 0..=min(n-1, m_cap-1)` (empty for `n = 0`). Slices are only valid during the call.
///
/// Recurrences (SPHEREPACK normalisation, $\bar P_0^0 = \sqrt{1/2}$): seeds at `n = 0, 1`,
/// then for `n >= 2` the three-term Bonnet recurrence in `n` for `m = 0, 1` and the
/// Schwarztrauber recurrence $\bar P_n^m = a\,\bar P_{n-2}^{m-2} + b\,\bar P_{n-2}^m - c\,\bar P_n^{m-2}$
/// for `m >= 2` (same coefficient structure as Fortran `abel`, `bbel`, `cbel`).
///
/// Fortran: sphcom.f / legin1 (Gaussian grids) and alin1 / rabcp1 (regular grids)
///
/// Difference from Fortran: Fortran advances in `m` for fixed `n` columns (`pmn(np1,i,km0..km2)`,
/// permuting `km0, km1, km2`); here the loop is over `n` with a 3-level ring over `n`, `n-1`,
/// `n-2`, and `m = 0, 1` also use recurrences in `n` instead of Fortran's separate `p0n`, `p1n` tables.
/// All arithmetic is `f64`.
pub(crate) fn stream_pbar_nh<F>(
    nlat: usize,
    max_n: usize,
    max_m_plus_1: usize,
    colats_nh: &[f64],
    mut emit: F,
) where
    F: FnMut(usize, usize, &[f64], &[f64]),
{
    // imid = number of northern-hemisphere colatitudes, from `0` (north pole) to the equator.
    let imid = colats_nh.len();
    let m_cap = max_m_plus_1.min(max_n + 1);
    let stride = m_cap * imid;
    // Three separate n-level buffers rotated via mem::swap so all slice borrows are disjoint (LLVM noalias).
    let mut lvl_nm2 = vec![0.0_f64; stride];
    let mut lvl_nm1 = vec![0.0_f64; stride];
    let mut lvl_cur = vec![0.0_f64; stride];
    let mut sin_th = Vec::with_capacity(imid);
    let mut cos_th = Vec::with_capacity(imid);
    for &th in colats_nh {
        let (s, c) = th.sin_cos();
        sin_th.push(s);
        cos_th.push(c);
    }

    // n = 0: Pbar_0^0 = sqrt(1/2) on every node (SPHEREPACK normalisation).
    let ssqr2 = 0.5_f64.sqrt();
    if m_cap >= 1 {
        lvl_nm2[..imid].fill(ssqr2);
        emit(0, 0, &lvl_nm2[..imid], &[]);
    }
    if max_n == 0 {
        return;
    }

    // n = 1: Pbar_1^0 = sqrt(3/2) cos(th) and Pbar_1^1 = sqrt(3/4) sin(th).
    {
        let m_lim = 1usize.min(m_cap - 1);
        let s32 = 1.5_f64.sqrt();
        let dst0 = &mut lvl_nm1[..imid];
        for i in 0..imid {
            dst0[i] = s32 * cos_th[i];
        }
        if m_lim >= 1 {
            let s34 = 0.75_f64.sqrt();
            let dst1 = &mut lvl_nm1[imid..2 * imid];
            for i in 0..imid {
                dst1[i] = s34 * sin_th[i];
            }
        }
        let cur_slice = &lvl_nm1[..(m_lim + 1) * imid];
        emit(1, m_lim, cur_slice, &lvl_nm2[..imid]);
    }

    // n >= 2: level n is written into lvl_cur from lvl_nm1 (n-1) and lvl_nm2 (n-2), then rotated.
    for n in 2..=max_n {
        let m_lim = n.min(m_cap - 1);
        let nf = n as f64;
        let c_num = 2.0 * nf + 1.0;

        // m = 0 via 3-term Bonnet recurrence
        {
            let a0 = (c_num * (2.0 * nf - 1.0)).sqrt() / nf;
            let b0 = ((nf - 1.0) / nf) * (c_num / (2.0 * nf - 3.0)).sqrt();
            let dst = &mut lvl_cur[..imid];
            let nm1 = &lvl_nm1[..imid];
            let nm2 = &lvl_nm2[..imid];
            for i in 0..imid {
                dst[i] = a0 * cos_th[i] * nm1[i] - b0 * nm2[i];
            }
        }

        // m = 1 via 3-term Bonnet recurrence
        if m_lim >= 1 {
            let denom1 = (nf - 1.0) * (nf + 1.0);
            let a1 = (c_num * (2.0 * nf - 1.0) / denom1).sqrt();
            let b1 = if n >= 3 {
                (c_num * nf * (nf - 2.0) / ((2.0 * nf - 3.0) * denom1)).sqrt()
            } else {
                0.0
            };
            let dst = &mut lvl_cur[imid..2 * imid];
            let nm1 = &lvl_nm1[imid..2 * imid];
            let nm2 = &lvl_nm2[imid..2 * imid];
            for i in 0..imid {
                dst[i] = a1 * cos_th[i] * nm1[i] - b1 * nm2[i];
            }
        }

        // m >= 2 via Schwarztrauber recurrence
        if m_lim >= 2 {
            let c_den = 2.0 * nf - 3.0;
            for m in 2..=m_lim {
                let mf = m as f64;
                let d1 = (mf + nf - 1.0) * (mf + nf);
                let abel = (c_num * (mf + nf - 2.0) * (mf + nf - 3.0) / (c_den * d1)).sqrt();
                let cbel = (((nf - mf + 1.0) * (nf - mf + 2.0)) / d1).sqrt();

                let (lo, hi) = lvl_cur.split_at_mut(m * imid);
                let dst = &mut hi[..imid];
                let cur_mm2 = &lo[(m - 2) * imid..(m - 1) * imid];
                let nm2_mm2 = &lvl_nm2[(m - 2) * imid..(m - 1) * imid];
                if m < n - 1 {
                    let bbel = (c_num * (nf - mf - 1.0) * (nf - mf) / (c_den * d1)).sqrt();
                    let nm2_m = &lvl_nm2[m * imid..(m + 1) * imid];
                    for i in 0..imid {
                        dst[i] = abel * nm2_mm2[i] + bbel * nm2_m[i] - cbel * cur_mm2[i];
                    }
                } else {
                    for i in 0..imid {
                        dst[i] = abel * nm2_mm2[i] - cbel * cur_mm2[i];
                    }
                }
            }
        }

        let _ = nlat;
        let cur_slice = &lvl_cur[..(m_lim + 1) * imid];
        let prev_m = (n - 1).min(m_cap - 1);
        let prev_slice = &lvl_nm1[..(prev_m + 1) * imid];
        emit(n, m_lim, cur_slice, prev_slice);

        std::mem::swap(&mut lvl_nm2, &mut lvl_nm1);
        std::mem::swap(&mut lvl_nm1, &mut lvl_cur);
    }
}

#[inline]
fn store_row_slice<T: SpharmFloat>(blk: &mut [T], local_row: usize, stride: usize, src: &[f64]) {
    if stride == 0 {
        return;
    }
    let dst = &mut blk[local_row * stride..(local_row + 1) * stride];
    for (d, &v) in dst.iter_mut().zip(src.iter().take(stride)) {
        *d = T::from_basis_f64(v);
    }
}

/// Equatorial-parity-split spherical harmonic tables with lazy, degree-bounded initialization.
///
/// Fortran: the combined initialisation of SPHEREPACK `shaesi`/`shsesi` (scalar), `vhaesi`/`vhsesi`
/// (vector) and `shagsi`/`vhagsi` (Gaussian), minus the FFT work arrays. Scalar and vector tables
/// are built independently on first use and grow on demand up to `max_ntrunc`.
#[derive(Debug)]
pub struct ParityHarmonicTables<T: SpharmFloat> {
    /// Number of colatitudes (`nlat >= 3`).
    pub nlat: usize,
    /// Number of longitudes (`nlon >= 1`).
    pub nlon: usize,
    /// `(nlat + 1)/2`: number of northern-hemisphere colatitudes including the equator for odd `nlat`.
    pub imid: usize,
    /// `nlat / 2`: number of latitudes strictly north of the equator (rows of equatorially odd functions).
    pub imm1: usize,
    /// Scalar zonal wavenumber count, `min(nlat, nlon/2 + 1)` (Fortran `mmax` in shaes/shses).
    pub mmax_scalar: usize,
    /// Vector zonal wavenumber count, `min(nlat, (nlon + 1)/2)` (Fortran `mmax` in vhaes/vhses).
    pub mmax_vector: usize,
    /// Maximum spherical harmonic degree permitted by this table handle (`< nlat`).
    pub max_ntrunc: usize,
    /// Regular (equally spaced, poles included) or Gaussian grid.
    pub gridtype: GridType,
    /// Northern-hemisphere colatitudes in radians (`len = imid`).
    pub colats_nh: Vec<f64>,
    /// Northern-hemisphere Gaussian weights (`len = imid`) for Gaussian grids, empty for Regular.
    pub weights_nh: Vec<f64>,
    /// Precomputed `weights_nh[i] / nlon` cast to `T` (`len = imid`) for Gaussian grids, empty for Regular.
    pub weights_div_nlon: Vec<T>,
    /// Precomputed trigonometric geometry and sectorial constants $c_m$.
    pub geom: GeometryTrig,
    scalar: RwLock<Option<Arc<ScalarTables<T>>>>,
    scalar_build_lock: Mutex<()>,
    vector: RwLock<Option<Arc<VectorTables<T>>>>,
    vector_build_lock: Mutex<()>,
}

impl<T: SpharmFloat> ParityHarmonicTables<T> {
    /// Construct harmonic table metadata and grid geometry (`gaqd` for Gaussian, uniform colatitudes
    /// for Regular) with `max_ntrunc = nlat - 1`.
    ///
    /// Errors: `nlat < 3` and `nlon < 1` return `Err`.
    ///
    /// Fortran: shaes.f (`shaesi`), vhaes.f (`vhaesi`), gaqd.f (Gaussian nodes and weights)
    pub fn new(nlat: usize, nlon: usize, gridtype: GridType) -> Result<Self, String> {
        Self::new_with_max_ntrunc(nlat, nlon, gridtype, nlat.saturating_sub(1))
    }

    /// Construct harmonic table metadata and grid geometry capped at `max_ntrunc` (`max_ntrunc < nlat`).
    pub fn new_with_max_ntrunc(
        nlat: usize,
        nlon: usize,
        gridtype: GridType,
        max_ntrunc: usize,
    ) -> Result<Self, String> {
        if nlat < 3 {
            return Err(format!("nlat must be >= 3, got {nlat}"));
        }
        if nlon < 1 {
            return Err(format!("nlon must be >= 1, got {nlon}"));
        }
        if max_ntrunc >= nlat {
            return Err(format!(
                "max_ntrunc must be < nlat ({nlat}), got {max_ntrunc}"
            ));
        }

        let imid = (nlat + 1) / 2;
        let imm1 = nlat / 2;
        let mmax_scalar = nlat.min(nlon / 2 + 1);
        let mmax_vector = nlat.min((nlon + 1) / 2);

        let (colats_nh, weights_nh) = match gridtype {
            GridType::Regular => {
                let dt = PI / ((nlat - 1) as f64);
                let colats = (0..imid).map(|i| (i as f64) * dt).collect();
                (colats, Vec::new())
            }
            GridType::Gaussian => {
                let (mut colats, mut wts) = gaussian_colats_wts(nlat)?;
                colats.truncate(imid);
                wts.truncate(imid);
                (colats, wts)
            }
        };

        let weights_div_nlon = if gridtype == GridType::Gaussian {
            let inv_nlon = 1.0 / (nlon as f64);
            weights_nh
                .iter()
                .map(|&w| T::from_f64(w * inv_nlon))
                .collect()
        } else {
            Vec::new()
        };

        let geom = GeometryTrig::new(nlat, &colats_nh);

        Ok(Self {
            nlat,
            nlon,
            imid,
            imm1,
            mmax_scalar,
            mmax_vector,
            max_ntrunc,
            gridtype,
            colats_nh,
            weights_nh,
            weights_div_nlon,
            geom,
            scalar: RwLock::new(None),
            scalar_build_lock: Mutex::new(()),
            vector: RwLock::new(None),
            vector_build_lock: Mutex::new(()),
        })
    }

    /// Return (lazily initializing up to `self.max_ntrunc`) the parity-split scalar tables.
    pub fn ensure_scalar(&self) -> Arc<ScalarTables<T>> {
        self.ensure_scalar_for(self.max_ntrunc)
    }

    /// Return (lazily initializing up to `self.max_ntrunc`) the parity-split vector tables.
    pub fn ensure_vector(&self) -> Arc<VectorTables<T>> {
        self.ensure_vector_for(self.max_ntrunc)
    }

    /// Return scalar tables covering at least `min(ntrunc, self.max_ntrunc)`, growing on demand.
    pub fn ensure_scalar_for(&self, ntrunc: usize) -> Arc<ScalarTables<T>> {
        let req = ntrunc.min(self.max_ntrunc);
        {
            let guard = self
                .scalar
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(ref existing) = *guard {
                if existing.max_ntrunc >= req {
                    return Arc::clone(existing);
                }
            }
        }
        let _build_guard = self
            .scalar_build_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let target = {
            let guard = self
                .scalar
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match *guard {
                Some(ref existing) if existing.max_ntrunc >= req => {
                    return Arc::clone(existing);
                }
                Some(ref existing) => req
                    .max(existing.max_ntrunc.saturating_mul(2))
                    .min(self.max_ntrunc),
                None => req,
            }
        };
        let built = Arc::new(self.build_scalar(target));
        let mut wguard = self
            .scalar
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *wguard = Some(Arc::clone(&built));
        built
    }

    /// Return vector tables covering at least `min(ntrunc, self.max_ntrunc)`, growing on demand.
    pub fn ensure_vector_for(&self, ntrunc: usize) -> Arc<VectorTables<T>> {
        let req = ntrunc.min(self.max_ntrunc);
        {
            let guard = self
                .vector
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(ref existing) = *guard {
                if existing.max_ntrunc >= req {
                    return Arc::clone(existing);
                }
            }
        }
        let _build_guard = self
            .vector_build_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let target = {
            let guard = self
                .vector
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match *guard {
                Some(ref existing) if existing.max_ntrunc >= req => {
                    return Arc::clone(existing);
                }
                Some(ref existing) => req
                    .max(existing.max_ntrunc.saturating_mul(2))
                    .min(self.max_ntrunc),
                None => req,
            }
        };
        let built = Arc::new(self.build_vector(target));
        let mut wguard = self
            .vector
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *wguard = Some(Arc::clone(&built));
        built
    }

    /// Return already-initialized scalar tables if present.
    pub fn scalar_if_init(&self) -> Option<Arc<ScalarTables<T>>> {
        self.scalar
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(Arc::clone)
    }

    /// Return already-initialized vector tables if present.
    pub fn vector_if_init(&self) -> Option<Arc<VectorTables<T>>> {
        self.vector
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(Arc::clone)
    }

    /// Total heap bytes currently allocated by cached scalar and vector parity tables.
    pub fn cached_table_bytes(&self) -> usize {
        let sb = self
            .scalar
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or(0, |s| s.bytes_allocated());
        let vb = self
            .vector
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or(0, |v| v.bytes_allocated());
        sb + vb
    }

    /// Build scalar tables $\bar P_n^m$ (and $Z_n^m$ on regular grids) up to `target_ntrunc`
    /// in parallel across zonal wavenumbers `m`.
    fn build_scalar(&self, target_ntrunc: usize) -> ScalarTables<T> {
        let target = target_ntrunc.min(self.max_ntrunc);
        let n_dim = target + 1;
        let mmax = self.mmax_scalar.min(n_dim);
        let imid = self.imid;
        let imm1 = self.imm1;
        let n_max_grid = self.nlat - 1;
        let is_gaussian = self.gridtype == GridType::Gaussian;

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
                    |(state, p_row), ((m, _ne, pe_blk), (_m_o, _no, po_blk))| {
                        state.init_strip(&self.geom, m, 0, imid);
                        for n in m..=target {
                            if n > m {
                                state.step_to_next(&self.geom, m, n);
                            }
                            // SPHEREPACK regular-grid ndo rule: skip n == nlat - 1 for odd m.
                            if !is_gaussian && n == n_max_grid && m % 2 == 1 {
                                continue;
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

        let (z_even, z_odd) = if is_gaussian {
            (None, None)
        } else {
            let mut ze = ParityTable::allocate_zero(n_dim, mmax, imid, true);
            let mut zo = ParityTable::allocate_zero(n_dim, mmax, imm1, false);
            let mut ze_blocks = ze.split_m_blocks_mut();
            let mut zo_blocks = zo.split_m_blocks_mut();

            stream_regular_scalar_z_windowed(
                self.nlat,
                target,
                mmax,
                &self.colats_nh,
                8,
                |m_start, m_end, n_stride, win_buf| {
                    let ze_win = &mut ze_blocks[m_start..m_end];
                    let zo_win = &mut zo_blocks[m_start..m_end];
                    ze_win.par_iter_mut().zip(zo_win.par_iter_mut()).for_each(
                        |((m, _ne, ze_blk), (_m_o, _no, zo_blk))| {
                            let m = *m;
                            let m_off = (m - m_start) * n_stride * imid;
                            for n in m..=target {
                                if n == n_max_grid && m % 2 == 1 {
                                    continue;
                                }
                                let row = &win_buf[m_off + n * imid..m_off + (n + 1) * imid];
                                let local_row = (n - m) / 2;
                                if (n - m) % 2 == 0 {
                                    store_row_slice(ze_blk, local_row, imid, row);
                                } else {
                                    store_row_slice(zo_blk, local_row, imm1, row);
                                }
                            }
                        },
                    );
                },
            );

            (Some(ze), Some(zo))
        };

        ScalarTables {
            max_ntrunc: target,
            p_even,
            p_odd,
            z_even,
            z_odd,
        }
    }

    /// Build vector tables $\bar V_n^m$, $\bar W_n^m$ (and $Z_{v,n}^m$, $Z_{w,n}^m$ on regular grids)
    /// up to `target_ntrunc` in parallel across zonal wavenumbers `m`.
    fn build_vector(&self, target_ntrunc: usize) -> VectorTables<T> {
        let target = target_ntrunc.min(self.max_ntrunc);
        let n_dim = target + 1;
        let mmax = self.mmax_vector.min(n_dim);
        let imid = self.imid;
        let imm1 = self.imm1;
        let n_max_grid = self.nlat - 1;
        let is_gaussian = self.gridtype == GridType::Gaussian;

        let mut v_even = ParityTable::allocate_zero(n_dim, mmax, imm1, true);
        let mut v_odd = ParityTable::allocate_zero(n_dim, mmax, imid, false);
        let mut w_even = ParityTable::allocate_zero(n_dim, mmax, imid, true);
        let mut w_odd = ParityTable::allocate_zero(n_dim, mmax, imm1, false);

        {
            let ve_blocks = v_even.split_m_blocks_mut();
            let vo_blocks = v_odd.split_m_blocks_mut();
            let we_blocks = w_even.split_m_blocks_mut();
            let wo_blocks = w_odd.split_m_blocks_mut();

            ve_blocks
                .into_par_iter()
                .zip(vo_blocks.into_par_iter())
                .zip(we_blocks.into_par_iter())
                .zip(wo_blocks.into_par_iter())
                .for_each_init(
                    || {
                        (
                            FixedMState::new(imid),
                            vec![0.0_f64; imid],
                            vec![0.0_f64; imid],
                        )
                    },
                    |(state, v_buf, w_buf),
                     ((((m, _, ve_blk), (_, _, vo_blk)), (_, _, we_blk)), (_, _, wo_blk))| {
                        if m == 0 {
                            if target < 1 {
                                return;
                            }
                            // V_n^0 = -P_n^1 for n = 1..=target; W_n^0 = 0.
                            state.init_strip(&self.geom, 1, 0, imid);
                            for n in 1..=target {
                                if n > 1 {
                                    state.step_to_next(&self.geom, 1, n);
                                }
                                if n == n_max_grid {
                                    continue;
                                }
                                state.emit_neg_p_into(v_buf);
                                let local_row = n / 2;
                                if n % 2 == 0 {
                                    store_row_slice(ve_blk, local_row, imm1, v_buf);
                                } else {
                                    store_row_slice(vo_blk, local_row, imid, v_buf);
                                }
                            }
                        } else {
                            state.init_strip(&self.geom, m, 0, imid);
                            for n in m..=target {
                                if n > m {
                                    state.step_to_next(&self.geom, m, n);
                                }
                                // SPHEREPACK ndo1/ndo2 rule: skip n == nlat - 1 for even m.
                                if n == n_max_grid && m % 2 == 0 {
                                    continue;
                                }
                                state.emit_vw_into(&self.geom, m, n, v_buf, w_buf);
                                let local_row = (n - m) / 2;
                                if (n - m) % 2 == 0 {
                                    store_row_slice(ve_blk, local_row, imm1, v_buf);
                                    store_row_slice(we_blk, local_row, imid, w_buf);
                                } else {
                                    store_row_slice(vo_blk, local_row, imid, v_buf);
                                    store_row_slice(wo_blk, local_row, imm1, w_buf);
                                }
                            }
                        }
                    },
                );
        }

        let (zv_even, zv_odd, zw_even, zw_odd) = if is_gaussian {
            (None, None, None, None)
        } else {
            let mut zve = ParityTable::allocate_zero(n_dim, mmax, imm1, true);
            let mut zvo = ParityTable::allocate_zero(n_dim, mmax, imid, false);
            let mut zwe = ParityTable::allocate_zero(n_dim, mmax, imid, true);
            let mut zwo = ParityTable::allocate_zero(n_dim, mmax, imm1, false);

            let mut zve_blocks = zve.split_m_blocks_mut();
            let mut zvo_blocks = zvo.split_m_blocks_mut();
            let mut zwe_blocks = zwe.split_m_blocks_mut();
            let mut zwo_blocks = zwo.split_m_blocks_mut();

            stream_regular_vector_zw_windowed(
                self.nlat,
                target,
                mmax,
                &self.colats_nh,
                8,
                |m_start, m_end, n_stride, win_buf| {
                    let zve_win = &mut zve_blocks[m_start..m_end];
                    let zvo_win = &mut zvo_blocks[m_start..m_end];
                    zve_win.par_iter_mut().zip(zvo_win.par_iter_mut()).for_each(
                        |((m, _, zve_blk), (_, _, zvo_blk))| {
                            let m = *m;
                            let m_off = (m - m_start) * n_stride * imid;
                            for n in m..=target {
                                if n == 0 || (n == n_max_grid && m % 2 == 0) {
                                    continue;
                                }
                                let row = &win_buf[m_off + n * imid..m_off + (n + 1) * imid];
                                let local_row = (n - m) / 2;
                                if (n - m) % 2 == 0 {
                                    store_row_slice(zve_blk, local_row, imm1, row);
                                } else {
                                    store_row_slice(zvo_blk, local_row, imid, row);
                                }
                            }
                        },
                    );
                },
                |m_start, m_end, n_stride, win_buf| {
                    let zwe_win = &mut zwe_blocks[m_start..m_end];
                    let zwo_win = &mut zwo_blocks[m_start..m_end];
                    zwe_win.par_iter_mut().zip(zwo_win.par_iter_mut()).for_each(
                        |((m, _, zwe_blk), (_, _, zwo_blk))| {
                            let m = *m;
                            if m == 0 {
                                return;
                            }
                            let m_off = (m - m_start) * n_stride * imid;
                            for n in m..=target {
                                if n == 0 || (n == n_max_grid && m % 2 == 0) {
                                    continue;
                                }
                                let row = &win_buf[m_off + n * imid..m_off + (n + 1) * imid];
                                let local_row = (n - m) / 2;
                                if (n - m) % 2 == 0 {
                                    store_row_slice(zwe_blk, local_row, imid, row);
                                } else {
                                    store_row_slice(zwo_blk, local_row, imm1, row);
                                }
                            }
                        },
                    );
                },
            );

            (Some(zve), Some(zvo), Some(zwe), Some(zwo))
        };

        VectorTables {
            max_ntrunc: target,
            v_even,
            v_odd,
            w_even,
            w_odd,
            zv_even,
            zv_odd,
            zw_even,
            zw_odd,
        }
    }
}
