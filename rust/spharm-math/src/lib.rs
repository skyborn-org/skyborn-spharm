//! Pure-Rust SPHEREPACK-compatible mathematical kernels.
//!
//! All Gaussian quadrature roots/weights, Clenshaw-Curtis quadrature kernels,
//! and associated Legendre recurrences are evaluated in `f64` using SPHEREPACK
//! normalization:
//! $$\int_0^\pi (\bar{P}_n^m(\theta))^2 \sin\theta\, d\theta = 1, \quad \bar{P}_0^0 = \frac{\sqrt{2}}{2}.$$
//! Output coefficient and basis tables support `T = f32` and `T = f64` via [`SpharmFloat`].
//!
//! Derived from NCAR SPHEREPACK 3.2 (J. Adams and P. Swarztrauber), see LICENSE.spherepack.
//!
//! Correspondence of the modules with the Fortran reference sources (`fortran_ref/src/fortran`
//! for the fixed-form SPHEREPACK files, `fortran_ref/src` for the Fortran 90 files):
//!
//! | Rust module | Fortran source |
//! |---|---|
//! | `gauss` | `gaqd.f` (`gaqd`, `cpdp`, `tpdp`) |
//! | `geodesic` | `ihgeod.f` (`ihgeod`, `ctos`, `stoc`) |
//! | `legendre` | `alf.f` (`alfk`, `lfim`, `lfin`, `lfpt`), `sphcom.f` (`dnlfk`, `dnlft`), `getlegfunc.f` |
//! | `reduced` | `reduced_gaussian_scalar.f90` (Legendre basis and derivative basis parts) |
//! | `regular_weights`, `tables` | see the documentation of these modules |
//!
//! Differences that apply to the whole crate: 0-based indexing, `f64` internal precision (the
//! Fortran routines mostly use single precision `real`), no workspace arrays (`wsave`, `lsave`,
//! `work`, `wlfim`), `Result<_, String>` instead of the Fortran `ierror` status code, and no
//! `hrfft` (the longitude FFT is not part of this crate).

pub mod alloc;
pub mod gauss;
pub mod geodesic;
pub mod legendre;
pub mod otf;
pub mod parallel;
pub mod reduced;
pub mod regular_weights;
pub mod tables;

use std::fmt::Debug;

pub use gauss::{gaussian_colats_wts, gaussian_lats_wts};
pub use geodesic::icosahedral_geodesic;
pub use legendre::{get_legendre_pbar, legendre_pbar};
pub use otf::{FixedMState, GeometryTrig};
pub use reduced::{ReducedBasisData, ReducedRowBasis};
pub use tables::{GridType, ParityHarmonicTables, ParityTable, ScalarTables, VectorTables};

/// Sealed floating-point storage trait implemented for `f32` and `f64`.
///
/// No direct Fortran counterpart. Describes the storage precision of the output tables: the kernels
/// compute in `f64` and results are narrowed with [`SpharmFloat::from_f64`] only when stored.
///
/// Difference from Fortran: the Fortran tables are typically single precision `real` (kernels such as
/// `gaqd` and `dnlfk` are double precision internally); here the choice between `f32` and `f64` storage
/// is a type parameter.
pub trait SpharmFloat: Copy + Send + Sync + Debug + 'static {
    /// The additive identity of the storage type, used to zero-initialize tables.
    const ZERO: Self;
    /// `true` when the storage type preserves full `f64` precision (`f64`), allowing
    /// derivative tables to be computed directly from cached scalar tables without precision loss.
    const IS_F64: bool;
    /// Converts an `f64` result into the storage type (a rounding cast for `f32`).
    fn from_f64(v: f64) -> Self;
    /// Converts a harmonic basis value (`P`, `V`, `W`, `Z`) into storage precision, flushing
    /// subnormal / near-subnormal magnitudes (`< 1e-20` for `f32`, `< 1e-250` for `f64`) to `0.0`
    /// so SIMD GEMM never hits x86_64 subnormal microcode traps.
    fn from_basis_f64(v: f64) -> Self;
    /// Widens a stored value back to `f64` (exact for both implementations).
    fn to_f64(self) -> f64;
}

/// Single precision storage, the precision of the Fortran `real` tables; narrowing uses `as f32`.
impl SpharmFloat for f32 {
    const ZERO: Self = 0.0;
    const IS_F64: bool = false;
    #[inline]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline]
    fn from_basis_f64(v: f64) -> Self {
        if v.abs() < 1e-20 {
            0.0
        } else {
            v as f32
        }
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

/// Double precision storage, lossless.
impl SpharmFloat for f64 {
    const ZERO: Self = 0.0;
    const IS_F64: bool = true;
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline]
    fn from_basis_f64(v: f64) -> Self {
        if v.abs() < 1e-250 {
            0.0
        } else {
            v
        }
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, PI};

    /// For several `nlat`, checks the lengths, that the weights sum to 2 and are positive, that the
    /// latitudes are antisymmetric about the equator and strictly decreasing, that the weights are
    /// symmetric, that odd `nlat` has an equatorial latitude of 0, and that `nlat = 0` is an error
    /// (Fortran `gaqd`: `ierror = 1`).
    #[test]
    fn test_gaussian_lats_wts_properties() {
        for &nlat in &[1usize, 2, 3, 4, 16, 37, 64, 128] {
            let (lats, wts) = gaussian_lats_wts(nlat).unwrap();
            assert_eq!(lats.len(), nlat);
            assert_eq!(wts.len(), nlat);

            let wsum: f64 = wts.iter().sum();
            assert!((wsum - 2.0).abs() < 1e-13, "nlat={nlat} sum={wsum}");

            for i in 0..nlat {
                assert!(wts[i] > 0.0);
                assert!((lats[i] + lats[nlat - 1 - i]).abs() < 1e-13);
                assert!((wts[i] - wts[nlat - 1 - i]).abs() < 1e-14);
                if i + 1 < nlat {
                    assert!(lats[i] > lats[i + 1]);
                }
            }
            if nlat % 2 == 1 {
                assert!(lats[nlat / 2].abs() < 1e-13);
            }
        }
        assert!(gaussian_lats_wts(0).is_err());
    }

    /// Checks closed forms of $\bar{P}_0^0$, $\bar{P}_1^0$ and $\bar{P}_1^1$ at one colatitude, the
    /// discrete orthonormality of $\bar{P}_n^m$ over Gaussian quadrature (`nlat = 32`, `ntrunc = 15`),
    /// finite values at the pole, and that `ntrunc >= nlat` is rejected.
    #[test]
    fn test_legendre_pbar_normalization_and_exact_values() {
        let theta = 0.7_f64;
        let p = get_legendre_pbar(10, 4, theta).unwrap();
        assert_eq!(p.len(), 5 * 6 / 2);

        // P_0^0 = sqrt(2)/2
        assert!((p[0] - 0.5_f64.sqrt()).abs() < 1e-15);
        // P_1^0 = sqrt(3/2)*cos(theta)
        assert!((p[1] - (1.5_f64.sqrt() * theta.cos())).abs() < 1e-15);
        // P_1^1 = sqrt(3/4)*sin(theta) at nm = 5
        assert!((p[5] - (0.75_f64.sqrt() * theta.sin())).abs() < 1e-15);

        // Orthogonality via Gauss quadrature on nlat = 32 up to ntrunc = 15
        let nlat = 32;
        let ntrunc = 15;
        let (colats, wts) = gaussian_colats_wts(nlat).unwrap();
        let all_p: Vec<Vec<f64>> = colats
            .iter()
            .map(|&th| get_legendre_pbar(nlat, ntrunc, th).unwrap())
            .collect();
        for m in 0..=5 {
            let base = m * (2 * ntrunc + 3 - m) / 2;
            for n1 in m..=10 {
                for n2 in m..=10 {
                    let dot: f64 = (0..nlat)
                        .map(|j| wts[j] * all_p[j][base + n1 - m] * all_p[j][base + n2 - m])
                        .sum();
                    let expected = if n1 == n2 { 1.0 } else { 0.0 };
                    assert!(
                        (dot - expected).abs() < 1e-13,
                        "m={m} n1={n1} n2={n2} dot={dot}"
                    );
                }
            }
        }

        // Poles must evaluate cleanly without NaN
        let p_pole = get_legendre_pbar(20, 19, 0.0).unwrap();
        assert!(p_pole.iter().all(|v| v.is_finite()));
        assert!(get_legendre_pbar(5, 5, FRAC_PI_2).is_err());
    }

    /// Checks that `m < 2` is rejected, that the point count is `10 * (m - 1)^2 + 2` (the `ihgeod` header), that the first two points are the poles, and that all values are finite and in range.
    #[test]
    fn test_icosahedral_geodesic_counts_and_poles() {
        assert!(icosahedral_geodesic(1).is_err());
        for m in [2usize, 3, 5, 10] {
            let (lats, lons) = icosahedral_geodesic(m).unwrap();
            let expected = 10 * (m - 1) * (m - 1) + 2;
            assert_eq!(lats.len(), expected);
            assert_eq!(lons.len(), expected);
            assert!((lats[0] - 90.0).abs() < 1e-6);
            assert!((lats[1] + 90.0).abs() < 1e-6);
            assert!(lats
                .iter()
                .all(|v| v.is_finite() && *v >= -90.01 && *v <= 90.01));
            assert!(lons
                .iter()
                .all(|v| v.is_finite() && *v >= -0.01 && *v <= 360.01));
        }
    }

    /// Checks that the scalar analysis tables are orthonormal against the synthesis tables on Regular and Gaussian grids, for even and odd `nlat`. On Regular grids `n = nlat - 1` is excluded for odd `m` (the `ndo` rule of the SPHEREPACK Fortran drivers).
    #[test]
    fn test_regular_and_gaussian_scalar_orthogonality_and_poles() {
        for &(nlat, nlon, grid) in &[
            (16usize, 32usize, GridType::Gaussian),
            (17usize, 36usize, GridType::Gaussian),
            (16usize, 32usize, GridType::Regular),
            (17usize, 36usize, GridType::Regular),
        ] {
            let tables = ParityHarmonicTables::<f64>::new(nlat, nlon, grid).unwrap();
            let sc = tables.ensure_scalar();

            // Check exact Clenshaw-Curtis / Gaussian orthogonality: sum_{i} Z_n^m * P_{n'}^m
            // Note: on full sphere, sum_full = 2 * sum_{i < imm1} + (equator if odd and n-m even)
            // On Regular grids, SPHEREPACK excludes n == nlat - 1 when m is odd (ndo rule).
            let is_odd_nlat = nlat % 2 == 1;
            for m in 0..tables.mmax_scalar.min(8) {
                let n_max = if grid == GridType::Regular && m % 2 == 1 {
                    nlat - 2
                } else {
                    nlat - 1
                };
                let ne = sc.p_even.rows_for_m(m, n_max);
                let pe = sc.p_even.block_for_m(m, n_max);
                let ze = sc.z_even.as_ref().map(|z| z.block_for_m(m, n_max));
                if grid == GridType::Gaussian {
                    assert!(sc.z_even.is_none() && sc.z_odd.is_none());
                } else {
                    assert!(sc.z_even.is_some() && sc.z_odd.is_some());
                }
                for r1 in 0..ne {
                    for r2 in 0..ne {
                        let mut dot = 0.0_f64;
                        for i in 0..tables.imm1 {
                            let z_val = match ze {
                                Some(z) => z[r1 * tables.imid + i],
                                None => tables.weights_nh[i] * pe[r1 * tables.imid + i],
                            };
                            dot += 2.0 * z_val * pe[r2 * tables.imid + i];
                        }
                        if is_odd_nlat {
                            let i = tables.imid - 1;
                            let z_val = match ze {
                                Some(z) => z[r1 * tables.imid + i],
                                None => tables.weights_nh[i] * pe[r1 * tables.imid + i],
                            };
                            dot += z_val * pe[r2 * tables.imid + i];
                        }
                        let expected = if r1 == r2 { 1.0 } else { 0.0 };
                        assert!(
                            (dot - expected).abs() < 1e-12,
                            "grid={grid:?} nlat={nlat} m={m} even r1={r1} r2={r2} dot={dot}"
                        );
                    }
                }

                let no = sc.p_odd.rows_for_m(m, n_max);
                let po = sc.p_odd.block_for_m(m, n_max);
                let zo = sc.z_odd.as_ref().map(|z| z.block_for_m(m, n_max));
                for r1 in 0..no {
                    for r2 in 0..no {
                        let mut dot = 0.0_f64;
                        for i in 0..tables.imm1 {
                            let z_val = match zo {
                                Some(z) => z[r1 * tables.imm1 + i],
                                None => tables.weights_nh[i] * po[r1 * tables.imm1 + i],
                            };
                            dot += 2.0 * z_val * po[r2 * tables.imm1 + i];
                        }
                        let expected = if r1 == r2 { 1.0 } else { 0.0 };
                        assert!(
                            (dot - expected).abs() < 1e-12,
                            "grid={grid:?} nlat={nlat} m={m} odd r1={r1} r2={r2} dot={dot}"
                        );
                    }
                }
            }
        }
    }

    /// Checks that the vector tables are finite everywhere (no polar division by zero on Regular grids) and that the vector spherical harmonics are orthonormal, including the `ndo` limit on the maximum degree for even and odd `m`.
    #[test]
    fn test_regular_and_gaussian_vector_tables_orthogonality_and_ndo_rule() {
        for &(nlat, nlon, grid) in &[
            (16usize, 32usize, GridType::Gaussian),
            (17usize, 36usize, GridType::Gaussian),
            (16usize, 32usize, GridType::Regular),
            (17usize, 36usize, GridType::Regular),
        ] {
            let tables = ParityHarmonicTables::<f64>::new(nlat, nlon, grid).unwrap();
            let vec_t = tables.ensure_vector();

            // Verify finite values everywhere (no polar division by zero on Regular grid)
            assert!(vec_t.v_even.data.iter().all(|v| v.is_finite()));
            assert!(vec_t.v_odd.data.iter().all(|v| v.is_finite()));
            assert!(vec_t.w_even.data.iter().all(|v| v.is_finite()));
            assert!(vec_t.w_odd.data.iter().all(|v| v.is_finite()));
            if grid == GridType::Gaussian {
                assert!(vec_t.zv_even.is_none() && vec_t.zv_odd.is_none());
                assert!(vec_t.zw_even.is_none() && vec_t.zw_odd.is_none());
            } else {
                let zve = vec_t.zv_even.as_ref().unwrap();
                let zvo = vec_t.zv_odd.as_ref().unwrap();
                let zwe = vec_t.zw_even.as_ref().unwrap();
                let zwo = vec_t.zw_odd.as_ref().unwrap();
                assert!(zve.data.iter().all(|v| v.is_finite()));
                assert!(zvo.data.iter().all(|v| v.is_finite()));
                assert!(zwe.data.iter().all(|v| v.is_finite()));
                assert!(zwo.data.iter().all(|v| v.is_finite()));
            }

            // Verify vector spherical harmonic biorthogonality:
            // integral (V_n^m * V_{n'}^m + W_n^m * W_{n'}^m) sin(theta) dtheta = delta_{n, n'}
            // for valid n in 1..nlat-1 (and n == nlat-1 when m is odd).
            let is_odd_nlat = nlat % 2 == 1;
            for m in 0..tables.mmax_vector.min(8) {
                let n_max = if m % 2 == 0 { nlat - 2 } else { nlat - 1 };

                // Even (n - m): V is odd across equator (imm1), W is even across equator (imid)
                let ne = vec_t.v_even.rows_for_m(m, n_max);
                let ve = vec_t.v_even.block_for_m(m, n_max);
                let zve = vec_t.zv_even.as_ref().map(|z| z.block_for_m(m, n_max));
                let we = vec_t.w_even.block_for_m(m, n_max);
                let zwe = vec_t.zw_even.as_ref().map(|z| z.block_for_m(m, n_max));
                for r1 in 0..ne {
                    let n1 = m + 2 * r1;
                    if n1 == 0 {
                        continue;
                    }
                    for r2 in 0..ne {
                        let n2 = m + 2 * r2;
                        if n2 == 0 {
                            continue;
                        }
                        let mut dot = 0.0_f64;
                        for i in 0..tables.imm1 {
                            let zv_val = match zve {
                                Some(z) => z[r1 * tables.imm1 + i],
                                None => tables.weights_nh[i] * ve[r1 * tables.imm1 + i],
                            };
                            let zw_val = match zwe {
                                Some(z) => z[r1 * tables.imid + i],
                                None => tables.weights_nh[i] * we[r1 * tables.imid + i],
                            };
                            dot += 2.0
                                * (zv_val * ve[r2 * tables.imm1 + i]
                                    + zw_val * we[r2 * tables.imid + i]);
                        }
                        if is_odd_nlat {
                            let i = tables.imid - 1;
                            let zw_val = match zwe {
                                Some(z) => z[r1 * tables.imid + i],
                                None => tables.weights_nh[i] * we[r1 * tables.imid + i],
                            };
                            dot += zw_val * we[r2 * tables.imid + i];
                        }
                        let expected = if r1 == r2 { 1.0 } else { 0.0 };
                        assert!(
                            (dot - expected).abs() < 1e-11,
                            "grid={grid:?} nlat={nlat} m={m} even n1={n1} n2={n2} dot={dot}"
                        );
                    }
                }

                // Odd (n - m): V is even across equator (imid), W is odd across equator (imm1)
                let no = vec_t.v_odd.rows_for_m(m, n_max);
                let vo = vec_t.v_odd.block_for_m(m, n_max);
                let zvo = vec_t.zv_odd.as_ref().map(|z| z.block_for_m(m, n_max));
                let wo = vec_t.w_odd.block_for_m(m, n_max);
                let zwo = vec_t.zw_odd.as_ref().map(|z| z.block_for_m(m, n_max));
                for r1 in 0..no {
                    for r2 in 0..no {
                        let mut dot = 0.0_f64;
                        for i in 0..tables.imm1 {
                            let zv_val = match zvo {
                                Some(z) => z[r1 * tables.imid + i],
                                None => tables.weights_nh[i] * vo[r1 * tables.imid + i],
                            };
                            let zw_val = match zwo {
                                Some(z) => z[r1 * tables.imm1 + i],
                                None => tables.weights_nh[i] * wo[r1 * tables.imm1 + i],
                            };
                            dot += 2.0
                                * (zv_val * vo[r2 * tables.imid + i]
                                    + zw_val * wo[r2 * tables.imm1 + i]);
                        }
                        if is_odd_nlat {
                            let i = tables.imid - 1;
                            let zv_val = match zvo {
                                Some(z) => z[r1 * tables.imid + i],
                                None => tables.weights_nh[i] * vo[r1 * tables.imid + i],
                            };
                            dot += zv_val * vo[r2 * tables.imid + i];
                        }
                        let expected = if r1 == r2 { 1.0 } else { 0.0 };
                        assert!(
                            (dot - expected).abs() < 1e-11,
                            "grid={grid:?} nlat={nlat} m={m} odd r1={r1} r2={r2} dot={dot}"
                        );
                    }
                }
            }
        }
    }

    /// Checks the reduced Gaussian row bookkeeping (`npoints`, `symmetric_pl`, `max_nlon`), that the `f32` basis and derivative basis are finite, and that the stored $d\bar{P}_n^m/d\theta$ equals $\sqrt{n(n+1)}$ times the vector basis $V_n^m$ of the full Gaussian tables.
    #[test]
    fn test_reduced_row_basis_and_f32_tables() {
        let pl = [16usize, 20, 24, 28, 32, 28, 24, 20, 16];
        let rb = ReducedRowBasis::<f32>::new(&pl).unwrap();
        assert_eq!(rb.nlat, 9);
        assert_eq!(rb.npoints, 208);
        assert!(rb.symmetric_pl);
        assert_eq!(rb.max_nlon, 32);

        let b5 = rb.ensure_dbasis(5).unwrap();
        let dpe = b5.dp_even.as_ref().unwrap();
        let dpo = b5.dp_odd.as_ref().unwrap();
        assert!(b5.p_even.data.iter().all(|v| v.is_finite()));
        assert!(dpe.data.iter().all(|v| v.is_finite()));
        assert!(dpo.data.iter().all(|v| v.is_finite()));

        // Verify dP/dtheta matches vector basis relation sqrt(n*(n+1))*V_n^m
        let full_tables = ParityHarmonicTables::<f64>::new(9, 32, GridType::Gaussian).unwrap();
        let vec_t = full_tables.ensure_vector();
        let rb64 = ReducedRowBasis::<f64>::new(&pl).unwrap();
        let b8 = rb64.ensure_dbasis(7).unwrap();
        let dpe64 = b8.dp_even.as_ref().unwrap();
        let dpo64 = b8.dp_odd.as_ref().unwrap();
        for m in 0..=5 {
            let ne = dpe64.rows_for_m(m, 7);
            let dp_e = dpe64.block_for_m(m, 7);
            let v_e = vec_t.v_even.block_for_m(m, 7);
            for r in 0..ne {
                let n = m + 2 * r;
                let scale = ((n * (n + 1)) as f64).sqrt();
                for i in 0..rb64.imm1 {
                    let diff = (dp_e[r * rb64.imm1 + i] - scale * v_e[r * rb64.imm1 + i]).abs();
                    assert!(diff < 1e-12, "m={m} n={n} i={i} diff={diff}");
                }
            }

            let no = dpo64.rows_for_m(m, 7);
            let dp_o = dpo64.block_for_m(m, 7);
            let v_o = vec_t.v_odd.block_for_m(m, 7);
            for r in 0..no {
                let n = m + 1 + 2 * r;
                let scale = ((n * (n + 1)) as f64).sqrt();
                for i in 0..rb64.imid {
                    let diff = (dp_o[r * rb64.imid + i] - scale * v_o[r * rb64.imid + i]).abs();
                    assert!(diff < 1e-12, "m={m} n={n} i={i} diff={diff}");
                }
            }
        }
    }

    /// Checks that `legendre_pbar` is finite at the south pole $\theta = \pi$ and that $\bar{P}_0^0 = \sqrt{2}/2$, $\bar{P}_1^0 = -\sqrt{3/2}$ there.
    #[test]
    fn test_theta_pi_colatitude_bounds() {
        let p = legendre_pbar(4, PI).unwrap();
        assert!(p.iter().all(|v| v.is_finite()));
        assert!((p[0] - 0.5_f64.sqrt()).abs() < 1e-15);
        assert!((p[1] + 1.5_f64.sqrt()).abs() < 1e-15);
    }

    /// Compares `FixedMState` (`otf.rs`) against `stream_pbar_nh` for `nlat = 3, 16, 17, 64`
    /// on both Gaussian and Regular grids, and verifies polar X-number accuracy at `nlat = 960`
    /// (`m = 639, 959` near poles and the spherical harmonic addition theorem at `n = 959`).
    #[test]
    fn test_otf_fixed_m_pbar_parity_and_extreme_degree() {
        use crate::tables::stream_pbar_nh;
        use rayon::prelude::*;

        for &(nlat, nlon, grid) in &[
            (3usize, 6usize, GridType::Regular),
            (3usize, 6usize, GridType::Gaussian),
            (16usize, 32usize, GridType::Regular),
            (17usize, 36usize, GridType::Gaussian),
            (64usize, 128usize, GridType::Regular),
            (64usize, 128usize, GridType::Gaussian),
        ] {
            let tables = ParityHarmonicTables::<f64>::new(nlat, nlon, grid).unwrap();
            let imid = tables.imid;
            let mut ref_p = vec![vec![0.0_f64; nlat * imid]; nlat];
            stream_pbar_nh(
                nlat,
                nlat - 1,
                nlat,
                &tables.colats_nh,
                |n, m_lim, cur_p, _| {
                    for m in 0..=m_lim {
                        ref_p[m][n * imid..(n + 1) * imid]
                            .copy_from_slice(&cur_p[m * imid..(m + 1) * imid]);
                    }
                },
            );

            let mut state = FixedMState::new(imid);
            let mut buf = vec![0.0_f64; imid];
            for m in 0..nlat {
                state.init_strip(&tables.geom, m, 0, imid);
                for n in m..nlat {
                    if n > m {
                        state.step_to_next(&tables.geom, m, n);
                    }
                    state.emit_p_into(&mut buf);
                    for i in 0..imid {
                        let expected = ref_p[m][n * imid + i];
                        let diff = (buf[i] - expected).abs();
                        assert!(
                            diff < 1e-12,
                            "grid={grid:?} nlat={nlat} m={m} n={n} i={i} got={} ref={expected} diff={diff}",
                            buf[i]
                        );
                    }
                }
            }
        }

        // Extreme degree nlat = 960 (Gaussian): check X-number polar stability and Addition Theorem at n = 959
        let nlat = 960usize;
        let tables = ParityHarmonicTables::<f64>::new(nlat, 1920, GridType::Gaussian).unwrap();
        let imid = tables.imid;
        let target_n = nlat - 1;

        // Compare m = 639, 959 near North Pole against get_legendre_pbar at i = 0, 1, 2
        for i in 0..3 {
            let p_ref = get_legendre_pbar(nlat, target_n, tables.colats_nh[i]).unwrap();
            for &m in &[639usize, 959usize] {
                let base = m * (2 * target_n - m + 3) / 2;
                let mut state = FixedMState::new(1);
                state.init_strip(&tables.geom, m, i, i + 1);
                let mut out = [0.0_f64; 1];
                for n in m..=target_n {
                    if n > m {
                        state.step_to_next(&tables.geom, m, n);
                    }
                    state.emit_p_into(&mut out);
                    let ref_val = p_ref[base + n - m];
                    assert!(out[0].is_finite());
                    assert!(
                        (out[0] - ref_val).abs() < 1e-11,
                        "nlat=960 i={i} m={m} n={n} got={} ref={ref_val}",
                        out[0]
                    );
                }
            }
        }

        // Spherical harmonic addition theorem at n = 959 across all imid = 480 latitudes:
        // sum_{m=0}^{n} eps_m * (P_n^m(theta_i))^2 == (2*n + 1) / 2
        let partial_sums: Vec<Vec<f64>> = (0..=target_n)
            .into_par_iter()
            .map_init(
                || (FixedMState::new(imid), vec![0.0_f64; imid]),
                |(state, out), m| {
                    state.init_strip(&tables.geom, m, 0, imid);
                    for n in (m + 1)..=target_n {
                        state.step_to_next(&tables.geom, m, n);
                    }
                    state.emit_p_into(out);
                    let eps = if m == 0 { 1.0 } else { 2.0 };
                    out.iter().map(|&v| eps * v * v).collect()
                },
            )
            .collect();

        let expected = (2 * target_n + 1) as f64 * 0.5;
        for i in 0..imid {
            let sum_i: f64 = partial_sums.iter().map(|v| v[i]).sum();
            let rel_err = (sum_i - expected).abs() / expected;
            assert!(
                rel_err < 1e-10,
                "addition theorem n=959 i={i} sum={sum_i} expected={expected} rel_err={rel_err}"
            );
        }
    }

    /// Verifies `FixedMState::emit_vw_into` and `emit_neg_p_into` (`m = 0`) against the explicit
    /// `stream_pbar_nh` vector harmonic formulas across `nlat = 16, 17, 64, 65` (including poles and equator).
    #[test]
    fn test_otf_vw_parity_and_poles() {
        use crate::tables::stream_pbar_nh;

        for &(nlat, nlon, grid) in &[
            (16usize, 32usize, GridType::Regular),
            (17usize, 36usize, GridType::Regular),
            (64usize, 128usize, GridType::Gaussian),
            (65usize, 130usize, GridType::Regular),
        ] {
            let tables = ParityHarmonicTables::<f64>::new(nlat, nlon, grid).unwrap();
            let imid = tables.imid;
            let mmax = tables.mmax_vector;

            // Collect reference P_{n}^{m} up to mmax + 1
            let p_m_cap = (mmax + 1).min(nlat);
            let mut ref_p = vec![vec![0.0_f64; p_m_cap * imid]; nlat];
            stream_pbar_nh(
                nlat,
                nlat - 1,
                p_m_cap,
                &tables.colats_nh,
                |n, m_lim, cur_p, _| {
                    ref_p[n][..(m_lim + 1) * imid].copy_from_slice(&cur_p[..(m_lim + 1) * imid]);
                },
            );

            let mut state = FixedMState::new(imid);
            let mut v_buf = vec![0.0_f64; imid];
            let mut w_buf = vec![0.0_f64; imid];

            // m = 0: V_n^0 = -P_n^1
            state.init_strip(&tables.geom, 1, 0, imid);
            for n in 1..nlat {
                if n > 1 {
                    state.step_to_next(&tables.geom, 1, n);
                }
                state.emit_neg_p_into(&mut v_buf);
                for i in 0..imid {
                    let expected = -ref_p[n][imid + i];
                    assert!(
                        (v_buf[i] - expected).abs() < 1e-12,
                        "grid={grid:?} nlat={nlat} m=0 n={n} i={i}"
                    );
                }
            }

            // m >= 1
            for m in 1..mmax {
                let mf = m as f64;
                state.init_strip(&tables.geom, m, 0, imid);
                for n in m..nlat {
                    if n > m {
                        state.step_to_next(&tables.geom, m, n);
                    }
                    state.emit_vw_into(&tables.geom, m, n, &mut v_buf, &mut w_buf);

                    let nf = n as f64;
                    let dcf_v = (4.0 * nf * (nf + 1.0)).sqrt();
                    let dcf_w =
                        ((2.0 * nf + 1.0) / (4.0 * nf * (nf + 1.0) * (2.0 * nf - 1.0))).sqrt();
                    for i in 0..imid {
                        let ref_v = if m == n {
                            ref_p[n][(n - 1) * imid + i] / (2.0 * (nf + 1.0)).sqrt()
                        } else {
                            let abel = ((nf + mf) * (nf - mf + 1.0)).sqrt() / dcf_v;
                            let bbel = ((nf - mf) * (nf + mf + 1.0)).sqrt() / dcf_v;
                            abel * ref_p[n][(m - 1) * imid + i]
                                - bbel * ref_p[n][(m + 1) * imid + i]
                        };
                        let ref_w = {
                            let abel = dcf_w * ((nf + mf) * (nf + mf - 1.0)).sqrt();
                            let prev_mm1 = ref_p[n - 1][(m - 1) * imid + i];
                            if m < n - 1 {
                                let bbel = dcf_w * ((nf - mf) * (nf - mf - 1.0)).sqrt();
                                abel * prev_mm1 + bbel * ref_p[n - 1][(m + 1) * imid + i]
                            } else {
                                abel * prev_mm1
                            }
                        };
                        assert!(
                            (v_buf[i] - ref_v).abs() < 1e-11,
                            "V mismatch grid={grid:?} nlat={nlat} m={m} n={n} i={i} got={} ref={ref_v}",
                            v_buf[i]
                        );
                        assert!(
                            (w_buf[i] - ref_w).abs() < 1e-11,
                            "W mismatch grid={grid:?} nlat={nlat} m={m} n={n} i={i} got={} ref={ref_w}",
                            w_buf[i]
                        );
                    }
                }
            }
        }
    }

    /// Compares parallel windowed `regular_weights` against the sequential reference and checks
    /// bounded `max_n = 31` orthogonality on `nlat = 64`.
    #[test]
    fn test_regular_windowed_vs_reference_and_bounded_max_n() {
        use crate::regular_weights::{
            compute_regular_scalar_z, compute_regular_vector_zw, stream_regular_scalar_z_windowed,
            stream_regular_vector_zw_windowed,
        };

        for &(nlat, nlon) in &[
            (3usize, 6usize),
            (16usize, 32usize),
            (17usize, 36usize),
            (64usize, 128usize),
            (65usize, 130usize),
            (181usize, 360usize),
            (182usize, 364usize),
        ] {
            let tables = ParityHarmonicTables::<f64>::new(nlat, nlon, GridType::Regular).unwrap();
            let imid = tables.imid;
            let mmax_s = tables.mmax_scalar;
            let mmax_v = tables.mmax_vector;

            // Scalar Z differential check
            let mut ref_z = vec![0.0_f64; mmax_s * nlat * imid];
            compute_regular_scalar_z(nlat, mmax_s, &tables.colats_nh, |m, n, row| {
                ref_z[(m * nlat + n) * imid..(m * nlat + n + 1) * imid].copy_from_slice(row);
            });
            let mut win_z = vec![0.0_f64; mmax_s * nlat * imid];
            stream_regular_scalar_z_windowed(
                nlat,
                nlat - 1,
                mmax_s,
                &tables.colats_nh,
                8,
                |m_start, m_end, n_stride, buf| {
                    for m in m_start..m_end {
                        for n in m..nlat {
                            let src = &buf[((m - m_start) * n_stride + n) * imid..][..imid];
                            let dst = &mut win_z[(m * nlat + n) * imid..][..imid];
                            dst.copy_from_slice(src);
                        }
                    }
                },
            );
            for (idx, (&a, &b)) in win_z.iter().zip(ref_z.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-13,
                    "scalar Z diff nlat={nlat} idx={idx} win={a} ref={b}"
                );
            }

            // Vector ZV / ZW differential check
            let mut ref_zv = vec![0.0_f64; mmax_v * nlat * imid];
            let mut ref_zw = vec![0.0_f64; mmax_v * nlat * imid];
            compute_regular_vector_zw(
                nlat,
                mmax_v,
                &tables.colats_nh,
                |m, n, row| {
                    ref_zv[(m * nlat + n) * imid..][..imid].copy_from_slice(row);
                },
                |m, n, row| {
                    ref_zw[(m * nlat + n) * imid..][..imid].copy_from_slice(row);
                },
            );
            let mut win_zv = vec![0.0_f64; mmax_v * nlat * imid];
            let mut win_zw = vec![0.0_f64; mmax_v * nlat * imid];
            stream_regular_vector_zw_windowed(
                nlat,
                nlat - 1,
                mmax_v,
                &tables.colats_nh,
                8,
                |m_start, m_end, n_stride, buf| {
                    for m in m_start..m_end {
                        for n in m..nlat {
                            let src = &buf[((m - m_start) * n_stride + n) * imid..][..imid];
                            win_zv[(m * nlat + n) * imid..][..imid].copy_from_slice(src);
                        }
                    }
                },
                |m_start, m_end, n_stride, buf| {
                    for m in m_start..m_end {
                        for n in m..nlat {
                            let src = &buf[((m - m_start) * n_stride + n) * imid..][..imid];
                            win_zw[(m * nlat + n) * imid..][..imid].copy_from_slice(src);
                        }
                    }
                },
            );
            for (idx, (&a, &b)) in win_zv.iter().zip(ref_zv.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-13,
                    "vector ZV diff nlat={nlat} idx={idx} win={a} ref={b}"
                );
            }
            for (idx, (&a, &b)) in win_zw.iter().zip(ref_zw.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-13,
                    "vector ZW diff nlat={nlat} idx={idx} win={a} ref={b}"
                );
            }
        }

        // Edge cases: nlat = 2 and non-equispaced colatitude fallback
        for &(nlat, mmax, perturb) in &[(2usize, 2usize, false), (17usize, 5usize, true)] {
            let imid = (nlat + 1) / 2;
            let dt = std::f64::consts::PI / ((nlat - 1) as f64);
            let colats_nh: Vec<f64> = (0..imid)
                .map(|i| (i as f64) * dt + if perturb && i > 0 { 1e-3 } else { 0.0 })
                .collect();

            let mut ref_z = vec![0.0_f64; mmax * nlat * imid];
            compute_regular_scalar_z(nlat, mmax, &colats_nh, |m, n, row| {
                ref_z[(m * nlat + n) * imid..][..imid].copy_from_slice(row);
            });
            let mut win_z = vec![0.0_f64; mmax * nlat * imid];
            stream_regular_scalar_z_windowed(
                nlat,
                nlat - 1,
                mmax,
                &colats_nh,
                4,
                |m_start, m_end, n_stride, buf| {
                    for m in m_start..m_end {
                        for n in m..nlat {
                            let src = &buf[((m - m_start) * n_stride + n) * imid..][..imid];
                            win_z[(m * nlat + n) * imid..][..imid].copy_from_slice(src);
                        }
                    }
                },
            );
            for (idx, (&a, &b)) in win_z.iter().zip(ref_z.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-13,
                    "edge scalar Z diff nlat={nlat} perturb={perturb} idx={idx} win={a} ref={b}"
                );
            }

            let mut ref_zv = vec![0.0_f64; mmax * nlat * imid];
            let mut ref_zw = vec![0.0_f64; mmax * nlat * imid];
            compute_regular_vector_zw(
                nlat,
                mmax,
                &colats_nh,
                |m, n, row| {
                    ref_zv[(m * nlat + n) * imid..][..imid].copy_from_slice(row);
                },
                |m, n, row| {
                    ref_zw[(m * nlat + n) * imid..][..imid].copy_from_slice(row);
                },
            );
            let mut win_zv = vec![0.0_f64; mmax * nlat * imid];
            let mut win_zw = vec![0.0_f64; mmax * nlat * imid];
            stream_regular_vector_zw_windowed(
                nlat,
                nlat - 1,
                mmax,
                &colats_nh,
                4,
                |m_start, m_end, n_stride, buf| {
                    for m in m_start..m_end {
                        for n in m..nlat {
                            let src = &buf[((m - m_start) * n_stride + n) * imid..][..imid];
                            win_zv[(m * nlat + n) * imid..][..imid].copy_from_slice(src);
                        }
                    }
                },
                |m_start, m_end, n_stride, buf| {
                    for m in m_start..m_end {
                        for n in m..nlat {
                            let src = &buf[((m - m_start) * n_stride + n) * imid..][..imid];
                            win_zw[(m * nlat + n) * imid..][..imid].copy_from_slice(src);
                        }
                    }
                },
            );
            for (idx, (&a, &b)) in win_zv.iter().zip(ref_zv.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-13,
                    "edge vector ZV diff nlat={nlat} perturb={perturb} idx={idx} win={a} ref={b}"
                );
            }
            for (idx, (&a, &b)) in win_zw.iter().zip(ref_zw.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-13,
                    "edge vector ZW diff nlat={nlat} perturb={perturb} idx={idx} win={a} ref={b}"
                );
            }
        }

        // Bounded max_ntrunc = 31 on Regular nlat = 64
        let tables_31 =
            ParityHarmonicTables::<f64>::new_with_max_ntrunc(64, 128, GridType::Regular, 31)
                .unwrap();
        let sc = tables_31.ensure_scalar();
        assert_eq!(sc.max_ntrunc, 31);
        let ze = sc.z_even.as_ref().unwrap();
        for m in 0..=31 {
            let ne = sc.p_even.rows_for_m(m, 31);
            let pe = sc.p_even.block_for_m(m, 31);
            let zeb = ze.block_for_m(m, 31);
            for r1 in 0..ne {
                for r2 in 0..ne {
                    let dot: f64 = (0..tables_31.imm1)
                        .map(|i| 2.0 * zeb[r1 * tables_31.imid + i] * pe[r2 * tables_31.imid + i])
                        .sum();
                    let expected = if r1 == r2 { 1.0 } else { 0.0 };
                    assert!(
                        (dot - expected).abs() < 1e-12,
                        "bounded T31 m={m} r1={r1} r2={r2} dot={dot}"
                    );
                }
            }
        }

        // Orthogonality check at high resolution (nlat = 361, odd nlat)
        let tables_361 = ParityHarmonicTables::<f64>::new(361, 720, GridType::Regular).unwrap();
        let sc_361 = tables_361.ensure_scalar();
        let ze_361 = sc_361.z_even.as_ref().unwrap();
        let zo_361 = sc_361.z_odd.as_ref().unwrap();
        for &m in &[0usize, 1, 2, 3, 32, 180] {
            let n_max = if m % 2 == 1 { 359 } else { 360 };
            let ne = sc_361.p_even.rows_for_m(m, n_max);
            let pe = sc_361.p_even.block_for_m(m, n_max);
            let zeb = ze_361.block_for_m(m, n_max);
            for r1 in 0..ne {
                for r2 in 0..ne {
                    let mut dot: f64 = (0..tables_361.imm1)
                        .map(|i| 2.0 * zeb[r1 * tables_361.imid + i] * pe[r2 * tables_361.imid + i])
                        .sum();
                    let eq = tables_361.imid - 1;
                    dot += zeb[r1 * tables_361.imid + eq] * pe[r2 * tables_361.imid + eq];
                    let expected = if r1 == r2 { 1.0 } else { 0.0 };
                    assert!(
                        (dot - expected).abs() < 1e-12,
                        "nlat=361 even m={m} r1={r1} r2={r2} dot={dot}"
                    );
                }
            }

            let no = sc_361.p_odd.rows_for_m(m, n_max);
            let po = sc_361.p_odd.block_for_m(m, n_max);
            let zob = zo_361.block_for_m(m, n_max);
            for r1 in 0..no {
                for r2 in 0..no {
                    let dot: f64 = (0..tables_361.imm1)
                        .map(|i| 2.0 * zob[r1 * tables_361.imm1 + i] * po[r2 * tables_361.imm1 + i])
                        .sum();
                    let expected = if r1 == r2 { 1.0 } else { 0.0 };
                    assert!(
                        (dot - expected).abs() < 1e-12,
                        "nlat=361 odd m={m} r1={r1} r2={r2} dot={dot}"
                    );
                }
            }
        }
    }

    /// Verifies `new_with_max_ntrunc`, `ensure_scalar_for` / `ensure_vector_for` lazy sizing,
    /// exponential growth, `max_ntrunc` capping, and `cached_table_bytes`.
    #[test]
    fn test_lazy_bounded_tables_growth_and_memory() {
        assert!(
            ParityHarmonicTables::<f64>::new_with_max_ntrunc(16, 32, GridType::Gaussian, 16)
                .is_err()
        );

        let tables =
            ParityHarmonicTables::<f64>::new_with_max_ntrunc(64, 128, GridType::Gaussian, 55)
                .unwrap();
        assert!(tables.scalar_if_init().is_none());
        assert!(tables.vector_if_init().is_none());
        assert_eq!(tables.cached_table_bytes(), 0);

        let s10 = tables.ensure_scalar_for(10);
        assert_eq!(s10.max_ntrunc, 10);
        assert!(s10.z_even.is_none() && s10.z_odd.is_none());
        let bytes_s10 = tables.cached_table_bytes();
        assert!(bytes_s10 > 0);

        // Request <= 10 reuses cached table without rebuilding
        let s8 = tables.ensure_scalar_for(8);
        assert_eq!(s8.max_ntrunc, 10);
        assert_eq!(tables.cached_table_bytes(), bytes_s10);

        // Request 15 grows to min(max(15, 2*10), 55) = 20
        let s15 = tables.ensure_scalar_for(15);
        assert_eq!(s15.max_ntrunc, 20);
        assert!(tables.cached_table_bytes() > bytes_s10);

        // Request above max_ntrunc caps at 55
        let s100 = tables.ensure_scalar_for(100);
        assert_eq!(s100.max_ntrunc, 55);

        // Vector lazy sizing & growth
        let v7 = tables.ensure_vector_for(7);
        assert_eq!(v7.max_ntrunc, 7);
        assert!(v7.zv_even.is_none() && v7.zw_odd.is_none());

        let v10 = tables.ensure_vector_for(10);
        assert_eq!(v10.max_ntrunc, 14);

        let v_full = tables.ensure_vector();
        assert_eq!(v_full.max_ntrunc, 55);

        // Regular grid allocates Z tables, so cached bytes are strictly larger than Gaussian at same size
        let reg = ParityHarmonicTables::<f64>::new_with_max_ntrunc(64, 128, GridType::Regular, 31)
            .unwrap();
        let gauss =
            ParityHarmonicTables::<f64>::new_with_max_ntrunc(64, 128, GridType::Gaussian, 31)
                .unwrap();
        assert!(reg.ensure_scalar().bytes_allocated() > gauss.ensure_scalar().bytes_allocated());
        assert!(reg.ensure_vector().bytes_allocated() > gauss.ensure_vector().bytes_allocated());
    }

    /// Verifies that `ParityHarmonicTables::<f32>` on `nlat = 256, nlon = 512` (both Gaussian and
    /// Regular, scalar and vector) contains zero `f32` subnormals or near-subnormals (`v == 0.0 ||
    /// v.abs() >= 1e-20`), precomputes `weights_div_nlon`, and preserves orthogonality.
    #[test]
    fn test_f32_tables_zero_subnormals_and_weights_div_nlon() {
        let assert_no_subnormals = |slice: &[f32], label: &str| {
            for (idx, &v) in slice.iter().enumerate() {
                assert!(v.is_finite(), "{label}[{idx}] not finite: {v}");
                assert!(
                    v == 0.0 || v.abs() >= 1e-20,
                    "{label}[{idx}] subnormal/near-subnormal: {v:e}"
                );
            }
        };

        for &grid in &[GridType::Gaussian, GridType::Regular] {
            let nlat = 256usize;
            let nlon = 512usize;
            let tables = ParityHarmonicTables::<f32>::new(nlat, nlon, grid).unwrap();
            if grid == GridType::Gaussian {
                assert_eq!(tables.weights_div_nlon.len(), tables.imid);
                for i in 0..tables.imid {
                    let expected = (tables.weights_nh[i] / (nlon as f64)) as f32;
                    assert_eq!(tables.weights_div_nlon[i], expected);
                }
            } else {
                assert!(tables.weights_div_nlon.is_empty());
            }

            let sc = tables.ensure_scalar();
            assert_no_subnormals(&sc.p_even.data, "p_even");
            assert_no_subnormals(&sc.p_odd.data, "p_odd");
            if let Some(ref ze) = sc.z_even {
                assert_no_subnormals(&ze.data, "z_even");
            }
            if let Some(ref zo) = sc.z_odd {
                assert_no_subnormals(&zo.data, "z_odd");
            }

            // Spot-check scalar orthogonality at m = 0, 10, 100 in f32
            for &m in &[0usize, 10usize, 100usize] {
                let n_max = if grid == GridType::Regular && m % 2 == 1 {
                    nlat - 2
                } else {
                    nlat - 1
                };
                let ne = sc.p_even.rows_for_m(m, n_max);
                let pe = sc.p_even.block_for_m(m, n_max);
                let ze = sc.z_even.as_ref().map(|z| z.block_for_m(m, n_max));
                for r1 in [0usize, ne - 1] {
                    for r2 in [0usize, ne - 1] {
                        let mut dot = 0.0_f64;
                        for i in 0..tables.imm1 {
                            let z_val = match ze {
                                Some(z) => z[r1 * tables.imid + i] as f64,
                                None => tables.weights_nh[i] * (pe[r1 * tables.imid + i] as f64),
                            };
                            dot += 2.0 * z_val * (pe[r2 * tables.imid + i] as f64);
                        }
                        let expected = if r1 == r2 { 1.0 } else { 0.0 };
                        assert!(
                            (dot - expected).abs() < 1e-4,
                            "f32 scalar ortho grid={grid:?} m={m} r1={r1} r2={r2} dot={dot}"
                        );
                    }
                }
            }

            let vt = tables.ensure_vector();
            assert_no_subnormals(&vt.v_even.data, "v_even");
            assert_no_subnormals(&vt.v_odd.data, "v_odd");
            assert_no_subnormals(&vt.w_even.data, "w_even");
            assert_no_subnormals(&vt.w_odd.data, "w_odd");
            if let Some(ref zve) = vt.zv_even {
                assert_no_subnormals(&zve.data, "zv_even");
            }
            if let Some(ref zvo) = vt.zv_odd {
                assert_no_subnormals(&zvo.data, "zv_odd");
            }
            if let Some(ref zwe) = vt.zw_even {
                assert_no_subnormals(&zwe.data, "zw_even");
            }
            if let Some(ref zwo) = vt.zw_odd {
                assert_no_subnormals(&zwo.data, "zw_odd");
            }
        }
    }

    #[test]
    fn test_scalar_entry_point_bounds_and_overflow_guards() {
        // Geodesic upper bound and overflow
        assert!(icosahedral_geodesic(10_000_000).is_err());
        assert!(icosahedral_geodesic(usize::MAX).is_err());
        assert!(icosahedral_geodesic(alloc::MAX_GEODESIC_M + 1).is_err());

        // Legendre upper bound and overflow
        assert!(legendre_pbar(10_000_000, FRAC_PI_2).is_err());
        assert!(legendre_pbar((1usize << 32) - 1, FRAC_PI_2).is_err());
        assert!(legendre_pbar(usize::MAX, FRAC_PI_2).is_err());
        assert!(legendre_pbar(alloc::MAX_LEGENDRE_NTRUNC + 1, FRAC_PI_2).is_err());

        // Gaussian quadrature upper bound and overflow
        assert!(gaussian_colats_wts(1usize << 40).is_err());
        assert!(gaussian_lats_wts(1usize << 40).is_err());
        assert!(gaussian_colats_wts(usize::MAX).is_err());
        assert!(gaussian_colats_wts(alloc::MAX_GAUSSIAN_NLAT + 1).is_err());

        // ReducedRowBasis pl sum overflow and upper bound
        let overflow_pl = [1usize << 62; 4];
        assert!(ReducedRowBasis::<f64>::new(&overflow_pl).is_err());
        let huge_pl = [alloc::MAX_REDUCED_NPOINTS / 2; 3];
        assert!(ReducedRowBasis::<f64>::new(&huge_pl).is_err());
    }

    /// Verifies `FixedMState::emit_dp_into` (including North Pole and `n = 0`) and parallel
    /// `ReducedRowBasis` parity against `ParityHarmonicTables` across even and odd `nlat`,
    /// including polar latitudes at high `m` (`nlat = 320, m = 319`).
    #[test]
    fn test_reduced_parallel_basis_parity_even_odd_and_high_m_poles() {
        // 1. Direct emit_dp_into check including North Pole (Regular grid) and n = 0
        let reg_tables = ParityHarmonicTables::<f64>::new(17, 36, GridType::Regular).unwrap();
        let reg_vec = reg_tables.ensure_vector();
        let imid = reg_tables.imid;
        let mut state = FixedMState::new(imid);
        let mut dp_buf = vec![0.0_f64; imid];
        for m in 0..=8 {
            state.init_strip(&reg_tables.geom, m, 0, imid);
            for n in m..=15 {
                if n > m {
                    state.step_to_next(&reg_tables.geom, m, n);
                }
                state.emit_dp_into(&reg_tables.geom, m, n, &mut dp_buf);
                if n == 0 {
                    assert!(dp_buf.iter().all(|&v| v == 0.0));
                    continue;
                }
                let scale = ((n * (n + 1)) as f64).sqrt();
                let local_row = (n - m) / 2;
                if (n - m) % 2 == 0 {
                    let v_blk = reg_vec.v_even.block_for_m(m, 15);
                    for i in 0..reg_tables.imm1 {
                        let expected = scale * v_blk[local_row * reg_tables.imm1 + i];
                        let diff = (dp_buf[i] - expected).abs();
                        assert!(
                            diff < 1e-12,
                            "regular emit_dp_into even m={m} n={n} i={i} got={} ref={expected} diff={diff}",
                            dp_buf[i]
                        );
                    }
                } else {
                    let v_blk = reg_vec.v_odd.block_for_m(m, 15);
                    for i in 0..imid {
                        let expected = scale * v_blk[local_row * imid + i];
                        let diff = (dp_buf[i] - expected).abs();
                        assert!(
                            diff < 1e-12,
                            "regular emit_dp_into odd m={m} n={n} i={i} got={} ref={expected} diff={diff}",
                            dp_buf[i]
                        );
                    }
                }
            }
        }

        // 2. ReducedRowBasis vs ParityHarmonicTables across even and odd nlat (including ntrunc = 0)
        for &nlat in &[3usize, 16, 17, 64, 65] {
            let pl = vec![2 * nlat; nlat];
            let rb = ReducedRowBasis::<f64>::new(&pl).unwrap();
            let pt = ParityHarmonicTables::<f64>::new(nlat, 2 * nlat, GridType::Gaussian).unwrap();
            let sc = pt.ensure_scalar();
            let vt = pt.ensure_vector();

            // ntrunc = 0 edge case
            let b0 = rb.ensure_dbasis(0).unwrap();
            assert_eq!(b0.ntrunc, 0);
            assert!((b0.p_even.block_for_m(0, 0)[0] - 0.5_f64.sqrt()).abs() < 1e-15);
            assert!(b0.dp_even.as_ref().unwrap().data.iter().all(|&v| v == 0.0));

            // Full truncation nlat - 1
            let ntrunc = nlat - 1;
            let b = rb.ensure_dbasis(ntrunc).unwrap();
            assert_eq!(b.ntrunc, ntrunc);
            let dpe = b.dp_even.as_ref().unwrap();
            let dpo = b.dp_odd.as_ref().unwrap();

            for m in 0..=ntrunc {
                // Scalar P parity
                let pe_red = b.p_even.block_for_m(m, ntrunc);
                let pe_full = sc.p_even.block_for_m(m, ntrunc);
                assert_eq!(pe_red.len(), pe_full.len());
                for (idx, (&a, &c)) in pe_red.iter().zip(pe_full.iter()).enumerate() {
                    assert!(
                        (a - c).abs() < 1e-12,
                        "p_even mismatch nlat={nlat} m={m} idx={idx} a={a} c={c}"
                    );
                }

                let po_red = b.p_odd.block_for_m(m, ntrunc);
                let po_full = sc.p_odd.block_for_m(m, ntrunc);
                assert_eq!(po_red.len(), po_full.len());
                for (idx, (&a, &c)) in po_red.iter().zip(po_full.iter()).enumerate() {
                    assert!(
                        (a - c).abs() < 1e-12,
                        "p_odd mismatch nlat={nlat} m={m} idx={idx} a={a} c={c}"
                    );
                }

                // Derivative dP/dtheta == sqrt(n*(n+1)) * V_n^m
                // ParityHarmonicTables excludes n == nlat - 1 for even m (SPHEREPACK ndo rule).
                let n_max_v = if m % 2 == 0 {
                    ntrunc.saturating_sub(1)
                } else {
                    ntrunc
                };
                let ne = dpe.rows_for_m(m, n_max_v);
                let dp_e = dpe.block_for_m(m, n_max_v);
                let v_e = vt.v_even.block_for_m(m, n_max_v);
                for r in 0..ne {
                    let n = m + 2 * r;
                    let scale = ((n * (n + 1)) as f64).sqrt();
                    for i in 0..rb.imm1 {
                        let expected = scale * v_e[r * rb.imm1 + i];
                        let diff = (dp_e[r * rb.imm1 + i] - expected).abs();
                        let tol = 1e-12 * (1.0 + scale + expected.abs());
                        assert!(
                            diff < tol,
                            "dp_even mismatch nlat={nlat} m={m} n={n} i={i} got={} ref={expected} diff={diff}",
                            dp_e[r * rb.imm1 + i]
                        );
                    }
                }

                let no = dpo.rows_for_m(m, n_max_v);
                let dp_o = dpo.block_for_m(m, n_max_v);
                let v_o = vt.v_odd.block_for_m(m, n_max_v);
                for r in 0..no {
                    let n = m + 1 + 2 * r;
                    let scale = ((n * (n + 1)) as f64).sqrt();
                    for i in 0..rb.imid {
                        let expected = scale * v_o[r * rb.imid + i];
                        let diff = (dp_o[r * rb.imid + i] - expected).abs();
                        let tol = 1e-12 * (1.0 + scale + expected.abs());
                        assert!(
                            diff < tol,
                            "dp_odd mismatch nlat={nlat} m={m} n={n} i={i} got={} ref={expected} diff={diff}",
                            dp_o[r * rb.imid + i]
                        );
                    }
                }
            }
        }

        // 3. Polar latitudes at high m (O160: nlat = 320, T = 319)
        let nlat = 320usize;
        let ntrunc = 319usize;
        let pl = vec![2 * nlat; nlat];
        let rb = ReducedRowBasis::<f64>::new(&pl).unwrap();
        let b = rb.ensure_dbasis(ntrunc).unwrap();
        let pt = ParityHarmonicTables::<f64>::new(nlat, 2 * nlat, GridType::Gaussian).unwrap();
        let sc = pt.ensure_scalar();
        let vt = pt.ensure_vector();
        let dpe = b.dp_even.as_ref().unwrap();
        let dpo = b.dp_odd.as_ref().unwrap();

        for &m in &[0usize, 1, 159, 318, 319] {
            let pe_r = b.p_even.block_for_m(m, ntrunc);
            let pe_f = sc.p_even.block_for_m(m, ntrunc);
            for (idx, (&a, &c)) in pe_r.iter().zip(pe_f.iter()).enumerate() {
                assert!(a.is_finite());
                assert!((a - c).abs() < 1e-12, "O160 p_even m={m} idx={idx}");
            }

            let n_max_v = if m % 2 == 0 { ntrunc - 1 } else { ntrunc };
            let ne = dpe.rows_for_m(m, n_max_v);
            let dp_e = dpe.block_for_m(m, n_max_v);
            let v_e = vt.v_even.block_for_m(m, n_max_v);
            for r in 0..ne {
                let n = m + 2 * r;
                let scale = ((n * (n + 1)) as f64).sqrt();
                for i in 0..4 {
                    let got = dp_e[r * rb.imm1 + i];
                    let expected = scale * v_e[r * rb.imm1 + i];
                    assert!(got.is_finite());
                    let tol = if m == 0 {
                        1e-12 * (1.0 + scale * rb.geom.inv_sin_th[i] + expected.abs())
                    } else {
                        1e-12 * (1.0 + scale + expected.abs())
                    };
                    assert!(
                        (got - expected).abs() < tol,
                        "O160 polar dp_even m={m} n={n} i={i} got={got} ref={expected}"
                    );
                }
            }

            let no = dpo.rows_for_m(m, n_max_v);
            let dp_o = dpo.block_for_m(m, n_max_v);
            let v_o = vt.v_odd.block_for_m(m, n_max_v);
            for r in 0..no {
                let n = m + 1 + 2 * r;
                let scale = ((n * (n + 1)) as f64).sqrt();
                for i in 0..4 {
                    let got = dp_o[r * rb.imid + i];
                    let expected = scale * v_o[r * rb.imid + i];
                    assert!(got.is_finite());
                    let tol = if m == 0 {
                        1e-12 * (1.0 + scale * rb.geom.inv_sin_th[i] + expected.abs())
                    } else {
                        1e-12 * (1.0 + scale + expected.abs())
                    };
                    assert!(
                        (got - expected).abs() < tol,
                        "O160 polar dp_odd m={m} n={n} i={i} got={got} ref={expected}"
                    );
                }
            }
        }
    }

    /// Verifies that `ReducedRowBasis` reuses cached max-truncation tables for smaller truncations,
    /// grows exponentially up to `nlat - 1`, and attaches derivative tables incrementally without
    /// rebuilding or copying cached scalar tables (for both `f64` and `f32`, even and odd `nlat`).
    #[test]
    fn test_reduced_basis_cache_reuse_growth_and_incremental_deriv() {
        use std::sync::Arc;

        for &nlat in &[64usize, 65usize] {
            let pl = vec![2 * nlat; nlat];

            // f64 path (incremental derivatives from cached scalar tables)
            let rb64 = ReducedRowBasis::<f64>::new(&pl).unwrap();
            assert_eq!(rb64.cached_table_bytes(), 0);

            let b31 = rb64.ensure_basis(31).unwrap();
            assert_eq!(b31.ntrunc, 31);
            assert!(b31.dp_even.is_none() && b31.dp_odd.is_none());
            let scalar_bytes = rb64.cached_table_bytes();
            assert_eq!(scalar_bytes, b31.bytes_allocated());

            // Smaller truncation reuses exact same Arc and zero extra bytes
            let b15 = rb64.ensure_basis(15).unwrap();
            assert!(Arc::ptr_eq(&b31, &b15));
            assert_eq!(rb64.cached_table_bytes(), scalar_bytes);

            // ensure_dbasis(31) attaches derivatives without rebuilding or copying p_even/p_odd
            let d31 = rb64.ensure_dbasis(31).unwrap();
            assert_eq!(d31.ntrunc, 31);
            assert!(Arc::ptr_eq(&b31.p_even, &d31.p_even));
            assert!(Arc::ptr_eq(&b31.p_odd, &d31.p_odd));
            assert!(d31.dp_even.is_some() && d31.dp_odd.is_some());
            assert!(rb64.cached_table_bytes() > scalar_bytes);

            // Smaller truncation ensure_dbasis reuses exact same Arc
            let d15 = rb64.ensure_dbasis(15).unwrap();
            assert!(Arc::ptr_eq(&d31, &d15));

            // Incremental f64 derivatives match fresh single-pass build
            let fresh64 = ReducedRowBasis::<f64>::new(&pl).unwrap();
            let f31 = fresh64.ensure_dbasis(31).unwrap();
            for (idx, (&a, &b)) in d31
                .dp_even
                .as_ref()
                .unwrap()
                .data
                .iter()
                .zip(f31.dp_even.as_ref().unwrap().data.iter())
                .enumerate()
            {
                assert!(
                    (a - b).abs() < 1e-12,
                    "f64 incremental dp_even mismatch nlat={nlat} idx={idx} inc={a} fresh={b}"
                );
            }
            for (idx, (&a, &b)) in d31
                .dp_odd
                .as_ref()
                .unwrap()
                .data
                .iter()
                .zip(f31.dp_odd.as_ref().unwrap().data.iter())
                .enumerate()
            {
                assert!(
                    (a - b).abs() < 1e-12,
                    "f64 incremental dp_odd mismatch nlat={nlat} idx={idx} inc={a} fresh={b}"
                );
            }

            // Exponential growth: 31 -> request 40 grows to min(max(40, 62), nlat - 1) = 62
            let b40 = rb64.ensure_basis(40).unwrap();
            assert_eq!(b40.ntrunc, 62);
            // Capped at nlat - 1
            let d_max = rb64.ensure_dbasis(nlat - 1).unwrap();
            assert_eq!(d_max.ntrunc, nlat - 1);

            // f32 path (incremental derivatives via FixedMState in f64, preserving exact f32 values)
            let rb32 = ReducedRowBasis::<f32>::new(&pl).unwrap();
            let bf31 = rb32.ensure_basis(31).unwrap();
            let df31 = rb32.ensure_dbasis(31).unwrap();
            assert!(Arc::ptr_eq(&bf31.p_even, &df31.p_even));
            assert!(Arc::ptr_eq(&bf31.p_odd, &df31.p_odd));

            let fresh32 = ReducedRowBasis::<f32>::new(&pl).unwrap();
            let ff31 = fresh32.ensure_dbasis(31).unwrap();
            assert_eq!(
                df31.dp_even.as_ref().unwrap().data,
                ff31.dp_even.as_ref().unwrap().data
            );
            assert_eq!(
                df31.dp_odd.as_ref().unwrap().data,
                ff31.dp_odd.as_ref().unwrap().data
            );
        }
    }

    /// Confirms that simultaneous `ensure_basis` and `ensure_dbasis` calls across multiple threads
    /// produce identical valid tables without deadlocks or partially initialized state.
    #[test]
    fn test_reduced_basis_concurrent_ensure_basis_and_dbasis() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let nlat = 65usize;
        let pl = vec![128usize; nlat];
        let rb = Arc::new(ReducedRowBasis::<f64>::new(&pl).unwrap());
        let ref_rb = ReducedRowBasis::<f64>::new(&pl).unwrap();
        let ref_full = ref_rb.ensure_dbasis(63).unwrap();

        let n_threads = 8usize;
        let barrier = Arc::new(Barrier::new(n_threads));
        let mut handles = Vec::with_capacity(n_threads);

        for tid in 0..n_threads {
            let rb_c = Arc::clone(&rb);
            let bar_c = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let req = match tid % 4 {
                    0 => 15,
                    1 => 31,
                    2 => 47,
                    _ => 63,
                };
                bar_c.wait();
                if tid % 2 == 0 {
                    let b = rb_c.ensure_basis(req).unwrap();
                    assert!(b.ntrunc >= req);
                    (req, false, b)
                } else {
                    let b = rb_c.ensure_dbasis(req).unwrap();
                    assert!(b.ntrunc >= req);
                    assert!(b.dp_even.is_some() && b.dp_odd.is_some());
                    (req, true, b)
                }
            }));
        }

        for h in handles {
            let (req, want_deriv, b) = h.join().unwrap();
            for m in 0..=req {
                let pe = b.p_even.block_for_m(m, req);
                let ref_pe = ref_full.p_even.block_for_m(m, req);
                assert_eq!(pe.len(), ref_pe.len());
                for (&a, &c) in pe.iter().zip(ref_pe.iter()) {
                    assert!((a - c).abs() < 1e-12);
                }
                if want_deriv {
                    let dpe = b.dp_even.as_ref().unwrap().block_for_m(m, req);
                    let ref_dpe = ref_full.dp_even.as_ref().unwrap().block_for_m(m, req);
                    assert_eq!(dpe.len(), ref_dpe.len());
                    for (&a, &c) in dpe.iter().zip(ref_dpe.iter()) {
                        assert!((a - c).abs() < 1e-12);
                    }
                    let dpo = b.dp_odd.as_ref().unwrap().block_for_m(m, req);
                    let ref_dpo = ref_full.dp_odd.as_ref().unwrap().block_for_m(m, req);
                    assert_eq!(dpo.len(), ref_dpo.len());
                    for (&a, &c) in dpo.iter().zip(ref_dpo.iter()) {
                        assert!((a - c).abs() < 1e-12);
                    }
                }
            }
        }

        // Subsequent calls reuse the final cached table
        let final_a = rb.ensure_dbasis(63).unwrap();
        let final_b = rb.ensure_basis(15).unwrap();
        assert!(Arc::ptr_eq(&final_a, &final_b));
    }
}
