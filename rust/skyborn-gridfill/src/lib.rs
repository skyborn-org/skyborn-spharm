//! Pure-Rust Poisson, Biharmonic, Screened-Poisson, and vector wind grid filling
//! for regular, Gaussian, and packed reduced Gaussian grids.
//!
//! Includes:
//! - [`poisson`]: Planar 5-point Poisson SOR relaxation (compatible with `ajdawson/gridfill`),
//!   accelerated with hoisted schedules, zero-copy `f64` C-order solves, and a 4-wide `[f64; 4]`
//!   shared-mask multi-RHS batch kernel.
//! - [`spherical`]: True spherical-metric conservative finite-volume solver & reusable
//!   [`SphericalGridFillPlan`] supporting `Harmonic`, `Screened`, `Biharmonic`, `Blend`,
//!   dynamic BFS gap-radius convergence, and 3D Cartesian vector wind filling.
//! - [`reduced`]: True spherical-metric conservative solver & reusable
//!   [`ReducedGridFillPlan`] on packed ECMWF-style reduced Gaussian grids (`pl[j]`).

mod convergence;
pub mod poisson;
pub mod reduced;
pub mod spherical;

pub use convergence::{
    compute_gap_radius_2d, compute_gap_radius_reduced, dynamic_max_iter_pcg, dynamic_max_iter_sor,
    optimal_sor_omega, theoretical_sor_rho,
};
pub use reduced::ReducedGridFillPlan;
pub use spherical::SphericalGridFillPlan;

/// Minimum scalar work elements before spinning up `rayon` parallel dispatch.
pub const PAR_WORK_THRESHOLD: usize = 16_384;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Sealed trait unifying `f32` and `f64` across grid-filling kernels while allowing
/// internal stencil accumulation and Krylov solvers to operate in `f64`.
pub trait GridFillFloat: sealed::Sealed + Copy + Send + Sync + PartialOrd + 'static {
    /// Additive identity (`0.0`).
    const ZERO: Self;
    /// Multiplicative identity (`1.0`).
    const ONE: Self;
    /// Not-a-Number sentinel.
    const NAN: Self;
    /// Scalar size in bytes (`4` for `f32`, `8` for `f64`).
    const BYTES: usize;

    /// Widen scalar to `f64`.
    fn to_f64(self) -> f64;
    /// Narrow `f64` to `Self`.
    fn from_f64(v: f64) -> Self;
    /// Return `true` when finite (neither `NaN` nor `+-Inf`).
    fn is_finite(self) -> bool;

    /// Borrow `&mut [Self]` directly as `&mut [f64]` when `Self` is `f64`.
    #[doc(hidden)]
    fn as_f64_slice_mut(_slice: &mut [Self]) -> Option<&mut [f64]> {
        None
    }
}

impl GridFillFloat for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const NAN: Self = f32::NAN;
    const BYTES: usize = 4;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }

    #[inline(always)]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
}

impl GridFillFloat for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const NAN: Self = f64::NAN;
    const BYTES: usize = 8;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }

    #[inline(always)]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    #[inline(always)]
    fn as_f64_slice_mut(slice: &mut [Self]) -> Option<&mut [f64]> {
        Some(slice)
    }
}

/// Initial guess strategy for masked / missing grid cells prior to iterative solving.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InitMode {
    /// Fill missing cells with a constant (default `0.0`).
    Constant(f64),
    /// Fill missing cells on each latitude ring with that ring's valid mean.
    ZonalMean,
    /// Fill missing segments on each latitude ring by cyclic/bounded linear interpolation.
    ZonalLinear,
}

impl Default for InitMode {
    fn default() -> Self {
        Self::ZonalMean
    }
}

/// PDE / variational operator used to fill masked grid regions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FillMethod {
    /// Harmonic Laplace equation (`-L u = 0`); satisfies the discrete maximum principle (`overshoot == 0`).
    Harmonic,
    /// Variational biharmonic (`L^T A L u = 0`); enforces `C^1` slope continuity across gap boundaries.
    Biharmonic,
    /// Convex blend `(1 - alpha) * (-A L) + alpha * l^2 * (L^T A L)` suppressing boundary Gibbs ringing.
    Blend {
        /// Weight in `[0.0, 1.0]` interpolating between harmonic (`0.0`) and biharmonic (`1.0`).
        alpha: f64,
        /// Crossover length scale in radians (default `0.05`).
        length_scale_rad: f64,
    },
    /// Screened Poisson / Helmholtz (`(-L + l^-2) u = l^-2 u_bg(phi)`); preserves the maximum principle
    /// while relaxing broad gaps toward the latitude-aware zonal-mean background.
    Screened {
        /// Screening length scale in radians (`> 0.0`).
        length_scale_rad: f64,
    },
}

impl Default for FillMethod {
    fn default() -> Self {
        Self::Harmonic
    }
}

impl FillMethod {
    /// Validate method parameters and return an error message if out of domain.
    pub fn validate(&self) -> Result<(), String> {
        match *self {
            Self::Harmonic | Self::Biharmonic => Ok(()),
            Self::Blend {
                alpha,
                length_scale_rad,
            } => {
                if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                    return Err(format!("blend alpha must lie in [0, 1], got {alpha}"));
                }
                if !length_scale_rad.is_finite() || length_scale_rad <= 0.0 {
                    return Err(format!(
                        "blend length_scale_rad must be finite and > 0, got {length_scale_rad}"
                    ));
                }
                Ok(())
            }
            Self::Screened { length_scale_rad } => {
                if !length_scale_rad.is_finite() || length_scale_rad <= 0.0 {
                    return Err(format!(
                        "screened length_scale_rad must be finite and > 0, got {length_scale_rad}"
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Scale-invariant stopping tolerance specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ToleranceSpec {
    /// Automatic scale-invariant relative tolerance (`1e-5`).
    Auto,
    /// Relative tolerance against normalized discrete PDE residual and Young error estimate.
    Relative(f64),
    /// Absolute tolerance against unnormalized discrete PDE residual `||D^{-1}(M u - b)||_inf`.
    Absolute(f64),
}

impl Default for ToleranceSpec {
    fn default() -> Self {
        Self::Auto
    }
}

/// Iteration budget specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaxIterSpec {
    /// Scale iteration cap dynamically from BFS gap radius `D_max` and tolerance.
    Auto,
    /// Fixed maximum iteration count.
    Fixed(u32),
}

impl Default for MaxIterSpec {
    fn default() -> Self {
        Self::Auto
    }
}

/// Unified solver configuration for spherical and reduced Gaussian grid filling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridFillOptions {
    /// PDE operator (`Harmonic`, `Biharmonic`, `Blend`, or `Screened`).
    pub method: FillMethod,
    /// Initial guess strategy for masked cells.
    pub init_mode: InitMode,
    /// Stopping tolerance (`Auto`, `Relative`, or `Absolute`).
    pub tol: ToleranceSpec,
    /// Maximum iterations (`Auto` or `Fixed`).
    pub max_iter: MaxIterSpec,
    /// Optional explicit SOR relaxation parameter `omega` in `(0, 2)`.
    /// When `None`, `SphericalGridFillPlan` and `ReducedGridFillPlan` select dynamic `omega*(D_max)`
    /// or SPD PCG automatically.
    pub omega: Option<f64>,
}

impl Default for GridFillOptions {
    fn default() -> Self {
        Self {
            method: FillMethod::Harmonic,
            init_mode: InitMode::ZonalMean,
            tol: ToleranceSpec::Auto,
            max_iter: MaxIterSpec::Auto,
            omega: None,
        }
    }
}

/// Structured convergence and geometry diagnostics returned by spherical and reduced solvers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridFillInfo {
    /// Whether the solver met the stopping criterion within `max_iter`.
    pub converged: bool,
    /// Number of iterations executed (`0` if `n_missing == 0`).
    pub n_iter: u32,
    /// Final normalized discrete PDE residual `||D^{-1}(M u - b)||_inf / scale`.
    pub rel_residual: f64,
    /// Final unnormalized discrete PDE residual `||D^{-1}(M u - b)||_inf`.
    pub abs_residual: f64,
    /// A-posteriori algebraic error estimate (Young estimate for SOR; step/residual estimate for PCG).
    pub est_error: f64,
    /// Maximum BFS geodesic hop distance from any masked cell to the nearest valid cell (`D_max`).
    pub gap_radius: u32,
    /// Relaxation parameter `omega` used by SOR (or `1.0` for parameter-free PCG / no-op).
    pub omega_used: f64,
    /// Number of missing cells filled.
    pub n_missing: usize,
}

impl GridFillInfo {
    pub(crate) fn empty() -> Self {
        Self {
            converged: true,
            n_iter: 0,
            rel_residual: 0.0,
            abs_residual: 0.0,
            est_error: 0.0,
            gap_radius: 0,
            omega_used: 1.0,
            n_missing: 0,
        }
    }
}

/// Compute initial-guess ring fill in cyclic or bounded mode (`ZonalMean`, `ZonalLinear`, or `Constant`)
/// for a single slice of contiguous rings.
#[allow(clippy::too_many_arguments)]
pub(crate) fn initialize_ring_values(
    ring: &mut [f64],
    mask: &[i32],
    mode: InitMode,
    cyclic: bool,
    fallback_val: f64,
    seg_s: &mut Vec<usize>,
    seg_s_val: &mut Vec<f64>,
    seg_e: &mut Vec<usize>,
    seg_e_val: &mut Vec<f64>,
) {
    let nlon = ring.len();
    match mode {
        InitMode::ZonalMean => {
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for (&val, &m) in ring.iter().zip(mask.iter()) {
                if m == 0 {
                    sum += val;
                    count += 1;
                }
            }
            if count > 0 {
                let mean = sum / (count as f64);
                for (dst, &m) in ring.iter_mut().zip(mask.iter()) {
                    if m != 0 {
                        *dst = mean;
                    }
                }
            } else if fallback_val.is_finite() {
                for (dst, &m) in ring.iter_mut().zip(mask.iter()) {
                    if m != 0 {
                        *dst = fallback_val;
                    }
                }
            }
        }
        InitMode::ZonalLinear => {
            seg_s.clear();
            seg_s_val.clear();
            seg_e.clear();
            seg_e_val.clear();
            for j in 0..nlon {
                let jm1 = if cyclic {
                    if j == 0 {
                        nlon - 1
                    } else {
                        j - 1
                    }
                } else if j == 0 {
                    1
                } else {
                    j - 1
                };
                if mask[jm1] == 0 && mask[j] != 0 {
                    seg_s.push(j);
                    seg_s_val.push(ring[jm1]);
                } else if mask[jm1] != 0 && mask[j] == 0 {
                    seg_e.push(j);
                    seg_e_val.push(ring[j]);
                }
            }
            let ns = seg_s.len();
            let ne = seg_e.len();
            if ns == 0 {
                for (dst, &m) in ring.iter_mut().zip(mask.iter()) {
                    if m != 0 {
                        *dst = fallback_val;
                    }
                }
            } else if ns == ne {
                if seg_s[0] < seg_e[0] {
                    for s in 0..ns {
                        let start = seg_s[s];
                        let end = seg_e[s];
                        let slope = (seg_e_val[s] - seg_s_val[s]) / ((end - start) as f64);
                        let base = seg_s_val[s];
                        for (off, jj) in (start..end).enumerate() {
                            ring[jj] = (off as f64) * slope + base;
                        }
                    }
                } else {
                    for s in 0..ns - 1 {
                        let start = seg_s[s];
                        let end = seg_e[s + 1];
                        let slope = (seg_e_val[s + 1] - seg_s_val[s]) / ((end - start) as f64);
                        let base = seg_s_val[s];
                        for (off, jj) in (start..end).enumerate() {
                            ring[jj] = (off as f64) * slope + base;
                        }
                    }
                    let start = seg_s[ns - 1];
                    let end = seg_e[0];
                    let denom = (nlon - start + end) as f64;
                    let base = seg_s_val[ns - 1];
                    let slope = (seg_e_val[0] - base) / denom;
                    let mut njj = 0usize;
                    for jj in start..nlon {
                        ring[jj] = (njj as f64) * slope + base;
                        njj += 1;
                    }
                    for jj in 0..end {
                        ring[jj] = (njj as f64) * slope + base;
                        njj += 1;
                    }
                }
            }
        }
        InitMode::Constant(c) => {
            for (dst, &m) in ring.iter_mut().zip(mask.iter()) {
                if m != 0 {
                    *dst = c;
                }
            }
        }
    }
}

/// Compute global mean of unmasked finite points, or `0.0` if none exist.
pub(crate) fn global_valid_mean(grid: &[f64], mask: &[i32]) -> f64 {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for (&v, &m) in grid.iter().zip(mask.iter()) {
        if m == 0 && v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    if count > 0 {
        sum / (count as f64)
    } else {
        0.0
    }
}

/// Compute per-ring latitude-aware zonal-mean background `u_bg(phi)`, falling back
/// to `global_mean` on all-missing latitude rings.
pub(crate) fn compute_zonal_background_regular(
    grid: &[f64],
    mask: &[i32],
    nlat: usize,
    nlon: usize,
    global_mean: f64,
) -> Vec<f64> {
    let mut u_bg = Vec::with_capacity(nlat);
    for j in 0..nlat {
        let off = j * nlon;
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for (&v, &m) in grid[off..off + nlon]
            .iter()
            .zip(mask[off..off + nlon].iter())
        {
            if m == 0 && v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        u_bg.push(if cnt > 0 {
            sum / (cnt as f64)
        } else {
            global_mean
        });
    }
    u_bg
}

pub(crate) fn compute_zonal_background_reduced(
    grid: &[f64],
    mask: &[i32],
    offsets: &[usize],
    global_mean: f64,
) -> Vec<f64> {
    let nlat = offsets.len() - 1;
    let mut u_bg = Vec::with_capacity(nlat);
    for j in 0..nlat {
        let s = offsets[j];
        let e = offsets[j + 1];
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for (&v, &m) in grid[s..e].iter().zip(mask[s..e].iter()) {
            if m == 0 && v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        u_bg.push(if cnt > 0 {
            sum / (cnt as f64)
        } else {
            global_mean
        });
    }
    u_bg
}

/// Conservative finite-volume ring metrics:
/// normalized weights `(cn, cs, cew)`, unnormalized conductances `(gn, gs, gew)`,
/// diagonal `diag_harm = gn + gs + 2*gew`, per-ring cell area factor `area` (`sin(theta) * dtheta`),
/// and `is_pole` flags.
pub(crate) struct SphericalRingMetrics {
    pub cn: Vec<f64>,
    pub cs: Vec<f64>,
    pub cew: Vec<f64>,
    pub gn: Vec<f64>,
    pub gs: Vec<f64>,
    pub gew: Vec<f64>,
    pub diag_harm: Vec<f64>,
    pub area: Vec<f64>,
    pub is_pole: Vec<bool>,
}

pub(crate) fn compute_spherical_ring_metrics(
    colat_rad: &[f64],
    pl: &[usize],
) -> Result<SphericalRingMetrics, String> {
    let nlat = colat_rad.len();
    if nlat < 3 || pl.len() != nlat {
        return Err("colat_rad and pl must match and have nlat >= 3".to_string());
    }
    for &c in colat_rad {
        if !c.is_finite() || !(0.0..=std::f64::consts::PI).contains(&c) {
            return Err("colatitude values must be finite and in [0, pi]".to_string());
        }
    }
    let increasing = colat_rad[1] > colat_rad[0];
    for j in 1..nlat {
        let diff = colat_rad[j] - colat_rad[j - 1];
        if (increasing && diff <= 0.0) || (!increasing && diff >= 0.0) {
            return Err("colatitude values must be strictly monotonic".to_string());
        }
    }

    let mut cn = vec![0.0_f64; nlat];
    let mut cs = vec![0.0_f64; nlat];
    let mut cew = vec![0.0_f64; nlat];
    let mut gn = vec![0.0_f64; nlat];
    let mut gs = vec![0.0_f64; nlat];
    let mut gew = vec![0.0_f64; nlat];
    let mut diag_harm = vec![0.0_f64; nlat];
    let mut area = vec![0.0_f64; nlat];
    let mut is_pole = vec![false; nlat];

    for j in 0..nlat {
        if pl[j] < 3 {
            return Err(format!(
                "each latitude ring must have at least 3 longitudes, got {}",
                pl[j]
            ));
        }
        let sin_j = colat_rad[j].sin();
        if sin_j < 1e-12 {
            is_pole[j] = true;
            let adj_j = if j == 0 { 1 } else { nlat - 2 };
            let half_dtheta = 0.5 * (colat_rad[adj_j] - colat_rad[j]).abs();
            // Polar cap area per longitude / dlam: (1 - cos(dtheta/2))
            area[j] = (1.0 - half_dtheta.cos()).max(1e-12);
            let g_pole = half_dtheta.sin().max(0.0) / (colat_rad[adj_j] - colat_rad[j]).abs();
            if j == 0 {
                gs[j] = g_pole;
                cs[j] = 1.0;
            } else {
                gn[j] = g_pole;
                cn[j] = 1.0;
            }
            diag_harm[j] = g_pole;
            continue;
        }
        let theta_n_mid = if j > 0 {
            0.5 * (colat_rad[j - 1] + colat_rad[j])
        } else {
            colat_rad[0]
        };
        let theta_s_mid = if j + 1 < nlat {
            0.5 * (colat_rad[j] + colat_rad[j + 1])
        } else {
            colat_rad[nlat - 1]
        };
        let dtheta_cell = (theta_s_mid - theta_n_mid).abs().max(1e-12);
        let dlam = 2.0 * std::f64::consts::PI / (pl[j] as f64);

        let gn_j = if j > 0 {
            theta_n_mid.sin().max(0.0) / (colat_rad[j] - colat_rad[j - 1]).abs()
        } else {
            0.0
        };
        let gs_j = if j + 1 < nlat {
            theta_s_mid.sin().max(0.0) / (colat_rad[j + 1] - colat_rad[j]).abs()
        } else {
            0.0
        };
        let gew_j = dtheta_cell / (sin_j * dlam * dlam);
        let tot = gn_j + gs_j + 2.0 * gew_j;
        gn[j] = gn_j;
        gs[j] = gs_j;
        gew[j] = gew_j;
        diag_harm[j] = tot;
        area[j] = (sin_j * dtheta_cell).max(1e-15);
        cn[j] = gn_j / tot;
        cs[j] = gs_j / tot;
        cew[j] = gew_j / tot;
    }

    Ok(SphericalRingMetrics {
        cn,
        cs,
        cew,
        gn,
        gs,
        gew,
        diag_harm,
        area,
        is_pole,
    })
}

/// Convert tangent horizontal wind `(u, v)` at colatitude `theta` and longitude `lambda`
/// to 3D Cartesian vector `(Vx, Vy, Vz)`.
#[inline(always)]
pub(crate) fn uv_to_cartesian(
    u: f64,
    v: f64,
    sin_theta: f64,
    cos_theta: f64,
    sin_lon: f64,
    cos_lon: f64,
) -> (f64, f64, f64) {
    let vx = -u * sin_lon - v * cos_theta * cos_lon;
    let vy = u * cos_lon - v * cos_theta * sin_lon;
    let vz = v * sin_theta;
    (vx, vy, vz)
}

/// Project 3D Cartesian vector `(Vx, Vy, Vz)` back onto the sphere's tangent basis `(e_lon, e_lat)`.
#[inline(always)]
pub(crate) fn cartesian_to_uv(
    vx: f64,
    vy: f64,
    vz: f64,
    sin_theta: f64,
    cos_theta: f64,
    sin_lon: f64,
    cos_lon: f64,
) -> (f64, f64) {
    let u = -vx * sin_lon + vy * cos_lon;
    let v = -(vx * cos_lon + vy * sin_lon) * cos_theta + vz * sin_theta;
    (u, v)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use crate::poisson::{
        poisson_fill_corder, poisson_fill_corder_shared_mask, poisson_fill_grids_strided,
        poisson_fill_slice_inplace, PoissonOptions,
    };
    use crate::reduced::{
        reduced_gaussian_fill_batch, reduced_gaussian_fill_uv_batch,
        reduced_gaussian_poisson_fill_batch, ReducedGridFillPlan,
    };
    use crate::spherical::{
        spherical_fill_batch, spherical_fill_uv_batch, spherical_poisson_fill_batch,
        SphericalGridFillPlan, SphericalOptions,
    };
    use crate::{
        compute_gap_radius_2d, compute_gap_radius_reduced, dynamic_max_iter_pcg,
        dynamic_max_iter_sor, optimal_sor_omega, FillMethod, GridFillOptions, InitMode,
        MaxIterSpec, ToleranceSpec,
    };

    #[test]
    fn bfs_gap_radius_and_dynamic_params() {
        // 0 missing -> D_max = 0
        let zmask = vec![0_i32; 16 * 32];
        assert_eq!(compute_gap_radius_2d(&zmask, 16, 32, true), 0);

        // 5x5 block inside 16x32 -> D_max = 3
        let mut mask = vec![0_i32; 16 * 32];
        for i in 5..10 {
            for j in 10..15 {
                mask[i * 32 + j] = 1;
            }
        }
        assert_eq!(compute_gap_radius_2d(&mask, 16, 32, true), 3);

        // Cyclic wraparound block of width 4 across j = 30, 31, 0, 1 and height 6 -> D_max = 2
        let mut cmask = vec![0_i32; 16 * 32];
        for i in 5..11 {
            for &j in &[30, 31, 0, 1] {
                cmask[i * 32 + j] = 1;
            }
        }
        assert_eq!(compute_gap_radius_2d(&cmask, 16, 32, true), 2);
        // Non-cyclic treats j=0 and j=31 as non-adjacent to each other, still width 2 from interior -> 2
        assert_eq!(compute_gap_radius_2d(&cmask, 16, 32, false), 2);

        // All masked -> fallback non-zero
        let all_m = vec![1_i32; 8 * 10];
        assert_eq!(compute_gap_radius_2d(&all_m, 8, 10, true), 10);

        // Reduced BFS
        let pl = vec![12, 16, 20, 20, 16, 12];
        let npts: usize = pl.iter().sum();
        let mut rmask = vec![0_i32; npts];
        // Mask entire ring 0 (12 pts) -> adjacent to ring 1 -> D_max = 1
        for i in 0..pl[0] {
            rmask[i] = 1;
        }
        assert_eq!(compute_gap_radius_reduced(&rmask, &pl), 1);
        // Also mask ring 1 -> ring 0 now at distance 2 from ring 2 -> D_max = 2
        for i in pl[0]..pl[0] + pl[1] {
            rmask[i] = 1;
        }
        assert_eq!(compute_gap_radius_reduced(&rmask, &pl), 2);

        assert!(optimal_sor_omega(1) > 1.0 && optimal_sor_omega(1) < 1.2);
        assert!(optimal_sor_omega(60) > 1.9 && optimal_sor_omega(60) <= 1.98);
        assert!(optimal_sor_omega(500) <= 1.98);
        assert!(dynamic_max_iter_sor(60, 1e-5) >= 1500);
        assert!(dynamic_max_iter_pcg(60) >= 700);
    }

    #[test]
    fn poisson_exact_parity_and_4wide_batch() {
        let nlat = 18;
        let nlon = 36;
        let plane = nlat * nlon;
        let nt = 9; // Exercises 2x 4-wide chunks + 1 remainder!

        let mut mask = vec![0_i32; plane];
        for i in 4..10 {
            for j in 8..18 {
                mask[i * nlon + j] = 1;
            }
        }
        mask[0..nlon].fill(1); // Full masked edge row

        let mut g_ref = vec![0.0_f64; nt * plane];
        for k in 0..nt {
            let amp = (k + 1) as f64 * 5.0;
            for i in 0..nlat {
                for j in 0..nlon {
                    let idx = k * plane + i * nlon + j;
                    if mask[i * nlon + j] != 0 {
                        g_ref[idx] = -123.0 + (k as f64);
                    } else {
                        let x = 2.0 * PI * (j as f64) / (nlon as f64);
                        let y = PI * (i as f64) / ((nlat - 1) as f64);
                        g_ref[idx] = 280.0 + amp * x.cos() * y.sin();
                    }
                }
            }
        }

        let opts = PoissonOptions {
            relaxc: 0.6,
            tolerance: 1e-7,
            itermax: 800,
            cyclic: true,
            init_mode: InitMode::ZonalMean,
        };

        let mut g_scalar = g_ref.clone();
        let mut ni_scalar = vec![0_u32; nt];
        let mut rm_scalar = vec![0.0_f64; nt];
        for k in 0..nt {
            let (ni, rm) = poisson_fill_slice_inplace(
                &mut g_scalar[k * plane..(k + 1) * plane],
                &mask,
                nlat,
                nlon,
                &opts,
            )
            .unwrap();
            ni_scalar[k] = ni;
            rm_scalar[k] = rm;
        }
        // Verify lanes converge at different iterations!
        assert!(ni_scalar[0] < ni_scalar[nt - 1]);

        let mut g_corder = g_ref.clone();
        let (ni_c, rm_c) =
            poisson_fill_corder_shared_mask(&mut g_corder, &mask, nt, nlat, nlon, &opts).unwrap();
        assert_eq!(ni_scalar, ni_c);
        assert_eq!(rm_scalar, rm_c);
        for (a, b) in g_scalar.iter().zip(g_corder.iter()) {
            assert!((a - b).abs() <= 1e-15);
        }

        let mut full_masks = Vec::with_capacity(nt * plane);
        for _ in 0..nt {
            full_masks.extend_from_slice(&mask);
        }
        let mut g_corder2 = g_ref.clone();
        let (ni_c2, rm_c2) =
            poisson_fill_corder(&mut g_corder2, Some(&full_masks), nt, nlat, nlon, &opts).unwrap();
        assert_eq!(ni_scalar, ni_c2);
        assert_eq!(rm_scalar, rm_c2);

        // Also verify strided `(nlat, nlon, ngrid)` parity!
        let mut g_strided = vec![0.0_f64; nt * plane];
        let mut m_strided = vec![0_i32; nt * plane];
        for k in 0..nt {
            for i in 0..nlat {
                for j in 0..nlon {
                    g_strided[(i * nlon + j) * nt + k] = g_ref[k * plane + i * nlon + j];
                    m_strided[(i * nlon + j) * nt + k] = mask[i * nlon + j];
                }
            }
        }
        let (ni_s, rm_s) = poisson_fill_grids_strided(
            &mut g_strided,
            [(nlon * nt) as isize, nt as isize, 1],
            &m_strided,
            [(nlon * nt) as isize, nt as isize, 1],
            [nlat, nlon, nt],
            &opts,
            0.0,
        )
        .unwrap();
        assert_eq!(ni_scalar, ni_s);
        assert_eq!(rm_scalar, rm_s);
        for k in 0..nt {
            for idx in 0..plane {
                let v = g_strided[idx * nt + k];
                assert!((v - g_scalar[k * plane + idx]).abs() <= 1e-15);
            }
        }
    }

    #[test]
    fn spherical_extreme_scales_and_pole_free_plus_s2n() {
        // Pole-free grid (-87.5 .. 87.5) with extreme magnitude 1e-5 (vorticity) and 1e5 (geopotential)
        let nlat = 20;
        let nlon = 36;
        let colat: Vec<f64> = (0..nlat)
            .map(|j| PI * (j as f64 + 0.5) / (nlat as f64))
            .collect();
        let mut mask = vec![0_i32; nlat * nlon];
        for i in 6..12 {
            for j in 10..20 {
                mask[i * nlon + j] = 1;
            }
        }

        for &scale_fac in &[1e-5_f64, 1e-3, 1e5] {
            let mut field = vec![0.0_f64; nlat * nlon];
            for i in 0..nlat {
                let lat = PI / 2.0 - colat[i];
                for j in 0..nlon {
                    let lon = 2.0 * PI * (j as f64) / (nlon as f64);
                    field[i * nlon + j] =
                        scale_fac * (2.0 + 0.5 * lat.cos() * lon.cos() + 0.2 * lat.sin());
                }
            }
            let plan = SphericalGridFillPlan::new(nlat, nlon, &colat, &mask).unwrap();
            for method in [
                FillMethod::Harmonic,
                FillMethod::Screened {
                    length_scale_rad: 0.3,
                },
                FillMethod::Biharmonic,
                FillMethod::Blend {
                    alpha: 0.5,
                    length_scale_rad: 0.05,
                },
            ] {
                let mut f = field.clone();
                for (dst, &m) in f.iter_mut().zip(mask.iter()) {
                    if m != 0 {
                        *dst = 0.0;
                    }
                }
                let opts = GridFillOptions {
                    method,
                    init_mode: InitMode::ZonalMean,
                    tol: ToleranceSpec::Auto,
                    max_iter: MaxIterSpec::Auto,
                    omega: None,
                };
                let info = plan.fill_slice(&mut f, &opts).unwrap();
                assert!(
                    info.converged && info.rel_residual <= 1e-5,
                    "scale={scale_fac}, method={method:?}, info={info:?}"
                );
                assert!(f.iter().all(|v| v.is_finite()));
            }
        }

        // N2S vs S2N invariance on regular grid with exact poles
        let nlat_p = 19;
        let colat_n2s: Vec<f64> = (0..nlat_p)
            .map(|j| PI * (j as f64) / ((nlat_p - 1) as f64))
            .collect();
        let colat_s2n: Vec<f64> = colat_n2s.iter().copied().rev().collect();
        let mut g_n2s = vec![0.0_f64; nlat_p * nlon];
        let mut m_n2s = vec![0_i32; nlat_p * nlon];
        let mut g_s2n = vec![0.0_f64; nlat_p * nlon];
        let mut m_s2n = vec![0_i32; nlat_p * nlon];
        let mut obs_min = f64::INFINITY;
        let mut obs_max = f64::NEG_INFINITY;
        for i in 0..nlat_p {
            let lat = PI / 2.0 - colat_n2s[i];
            let si = nlat_p - 1 - i;
            for j in 0..nlon {
                let lon = 2.0 * PI * (j as f64) / (nlon as f64);
                let val = 280.0 + 15.0 * lat.cos() * lon.cos() + 5.0 * lat.sin();
                let masked = (i >= 5 && i <= 11 && j >= 10 && j <= 20) || i == 0;
                if masked {
                    m_n2s[i * nlon + j] = 1;
                    m_s2n[si * nlon + j] = 1;
                    g_n2s[i * nlon + j] = f64::NAN;
                    g_s2n[si * nlon + j] = f64::NAN;
                } else {
                    g_n2s[i * nlon + j] = val;
                    g_s2n[si * nlon + j] = val;
                    obs_min = obs_min.min(val);
                    obs_max = obs_max.max(val);
                }
            }
        }
        let sopts = SphericalOptions {
            omega: Some(1.4),
            tolerance: 1e-8,
            itermax: 2000,
            init_mode: InitMode::ZonalMean,
        };
        let (_, r1) =
            spherical_poisson_fill_batch(&mut g_n2s, None, 1, nlat_p, nlon, &colat_n2s, &sopts)
                .unwrap();
        let (_, r2) =
            spherical_poisson_fill_batch(&mut g_s2n, None, 1, nlat_p, nlon, &colat_s2n, &sopts)
                .unwrap();
        assert!(r1[0] <= 1e-8 && r2[0] <= 1e-8);
        for i in 0..nlat_p {
            let si = nlat_p - 1 - i;
            for j in 0..nlon {
                let v = g_n2s[i * nlon + j];
                assert!(v.is_finite() && v >= obs_min - 1e-8 && v <= obs_max + 1e-8);
                assert!((v - g_s2n[si * nlon + j]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn spherical_large_gap_pcg_and_biharmonic_smoothness() {
        // Large gap D_max >= 60 with MaxIterSpec::Auto!
        let nlat = 140;
        let nlon = 256;
        let colat: Vec<f64> = (0..nlat)
            .map(|j| PI * (j as f64 + 0.5) / (nlat as f64))
            .collect();
        let mut mask = vec![0_i32; nlat * nlon];
        // Mask a 122-wide longitude band and 130-tall latitude band -> D_max >= 60!
        for i in 5..135 {
            for j in 60..182 {
                mask[i * nlon + j] = 1;
            }
        }
        let plan = SphericalGridFillPlan::new(nlat, nlon, &colat, &mask).unwrap();
        assert!(plan.gap_radius() >= 60, "D_max={}", plan.gap_radius());

        let mut field = vec![0.0_f64; nlat * nlon];
        let mut obs_min = f64::INFINITY;
        let mut obs_max = f64::NEG_INFINITY;
        for i in 0..nlat {
            let lat = PI / 2.0 - colat[i];
            for j in 0..nlon {
                let lon = 2.0 * PI * (j as f64) / (nlon as f64);
                let val = 250.0 + 30.0 * lat.cos() * lon.cos() + 10.0 * lat.sin();
                if mask[i * nlon + j] == 0 {
                    field[i * nlon + j] = val;
                    obs_min = obs_min.min(val);
                    obs_max = obs_max.max(val);
                } else {
                    field[i * nlon + j] = f64::NAN;
                }
            }
        }

        let mut f_harm = field.clone();
        let info_h = plan
            .fill_slice(
                &mut f_harm,
                &GridFillOptions {
                    method: FillMethod::Harmonic,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(info_h.converged && info_h.rel_residual <= 1e-5);
        for &v in &f_harm {
            assert!(v >= obs_min - 1e-6 && v <= obs_max + 1e-6);
        }

        // Smaller grid comparing Harmonic vs Biharmonic vs Blend on smooth harmonic truth + 1-cell peninsula
        let nl = 32;
        let nm = 64;
        let colat_s: Vec<f64> = (0..nl)
            .map(|j| PI * (j as f64 + 0.5) / (nl as f64))
            .collect();
        let mut mask_s = vec![0_i32; nl * nm];
        for i in 8..22 {
            for j in 16..40 {
                mask_s[i * nm + j] = 1;
            }
        }
        // Thin 1-cell valid peninsula jutting into the gap!
        for j in 16..30 {
            mask_s[15 * nm + j] = 0;
        }
        let mut truth = vec![0.0_f64; nl * nm];
        for i in 0..nl {
            let lat = PI / 2.0 - colat_s[i];
            for j in 0..nm {
                let lon = 2.0 * PI * (j as f64) / (nm as f64);
                truth[i * nm + j] = 280.0
                    + 25.0 * lat.cos() * lon.cos()
                    + 8.0 * (2.0 * lat).sin() * (2.0 * lon).sin();
            }
        }
        let mut g_h = truth.clone();
        let mut g_b = truth.clone();
        let mut g_bl = truth.clone();
        for idx in 0..nl * nm {
            if mask_s[idx] != 0 {
                g_h[idx] = 0.0;
                g_b[idx] = 0.0;
                g_bl[idx] = 0.0;
            }
        }
        let ih = spherical_fill_batch(
            &mut g_h,
            Some(&mask_s),
            1,
            nl,
            nm,
            &colat_s,
            &GridFillOptions {
                method: FillMethod::Harmonic,
                ..Default::default()
            },
        )
        .unwrap();
        let ib = spherical_fill_batch(
            &mut g_b,
            Some(&mask_s),
            1,
            nl,
            nm,
            &colat_s,
            &GridFillOptions {
                method: FillMethod::Biharmonic,
                ..Default::default()
            },
        )
        .unwrap();
        let ibl = spherical_fill_batch(
            &mut g_bl,
            Some(&mask_s),
            1,
            nl,
            nm,
            &colat_s,
            &GridFillOptions {
                method: FillMethod::Blend {
                    alpha: 0.5,
                    length_scale_rad: 0.1,
                },
                ..Default::default()
            },
        )
        .unwrap();
        assert!(ih[0].converged && ib[0].converged && ibl[0].converged);

        let rmse = |g: &[f64]| -> f64 {
            let mut sq = 0.0_f64;
            let mut c = 0usize;
            for idx in 0..nl * nm {
                if mask_s[idx] != 0 {
                    let d = g[idx] - truth[idx];
                    sq += d * d;
                    c += 1;
                }
            }
            (sq / (c as f64)).sqrt()
        };
        assert!(rmse(&g_b) < rmse(&g_h));
        assert!(rmse(&g_bl) < rmse(&g_h));
    }

    #[test]
    fn spherical_and_reduced_vector_uv_cross_polar() {
        // Uniform cross-polar flow V = (U0, 0, 0) -> u = -U0 sin(lon), v = -U0 cos(lon) * cos(colat)
        let nlat = 25;
        let nlon = 48;
        let colat: Vec<f64> = (0..nlat)
            .map(|j| PI * (j as f64) / ((nlat - 1) as f64))
            .collect();
        let lon: Vec<f64> = (0..nlon)
            .map(|i| 2.0 * PI * (i as f64) / (nlon as f64))
            .collect();

        let u0 = 30.0_f64;
        let mut u_true = vec![0.0_f64; nlat * nlon];
        let mut v_true = vec![0.0_f64; nlat * nlon];
        let mut mask_u = vec![0_i32; nlat * nlon];
        let mut mask_v = vec![0_i32; nlat * nlon];
        for j in 0..nlat {
            let ct = colat[j].cos();
            for i in 0..nlon {
                let idx = j * nlon + i;
                u_true[idx] = -u0 * lon[i].sin();
                v_true[idx] = -u0 * ct * lon[i].cos();
                if j <= 3 {
                    mask_u[idx] = 1;
                    mask_v[idx] = 1;
                }
            }
        }
        // Extra mismatched mask cell in v only
        mask_v[10 * nlon + 12] = 1;

        let mut u = u_true.clone();
        let mut v = v_true.clone();
        for idx in 0..nlat * nlon {
            if mask_u[idx] != 0 {
                u[idx] = 0.0;
            }
            if mask_v[idx] != 0 {
                v[idx] = 0.0;
            }
        }

        let infos = spherical_fill_uv_batch(
            &mut u,
            &mut v,
            Some(&mask_u),
            Some(&mask_v),
            1,
            nlat,
            nlon,
            &colat,
            &lon,
            &GridFillOptions {
                method: FillMethod::Biharmonic,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(infos[0].converged);

        let mut max_err = 0.0_f64;
        for j in 0..=3 {
            for i in 0..nlon {
                let idx = j * nlon + i;
                let err = ((u[idx] - u_true[idx]).powi(2) + (v[idx] - v_true[idx]).powi(2)).sqrt();
                max_err = max_err.max(err);
            }
        }
        assert!(max_err < 1.0, "polar vector max_err={max_err}");

        // Reduced Gaussian O24 vector wind & all 4 methods + 4-color disjointness check
        let half = 16usize;
        let r_nlat = 2 * half;
        let mut pl = Vec::with_capacity(r_nlat);
        for j in 0..half {
            pl.push(16 + 4 * j);
        }
        for j in (0..half).rev() {
            pl.push(16 + 4 * j);
        }
        let r_colat: Vec<f64> = (0..r_nlat)
            .map(|j| PI * ((j as f64) + 0.5) / (r_nlat as f64))
            .collect();
        let npts: usize = pl.iter().sum();

        let mut ru_true = vec![0.0_f64; npts];
        let mut rv_true = vec![0.0_f64; npts];
        let mut rmask = vec![0_i32; npts];
        let mut off = 0usize;
        for j in 0..r_nlat {
            let p = pl[j];
            let ct = r_colat[j].cos();
            for i in 0..p {
                let lam = 2.0 * PI * (i as f64) / (p as f64);
                ru_true[off + i] = -u0 * lam.sin();
                rv_true[off + i] = -u0 * ct * lam.cos();
                if j <= 2 || (j >= 10 && j <= 18 && i >= p / 4 && i <= p / 2) {
                    rmask[off + i] = 1;
                }
            }
            off += p;
        }
        let mut ru = ru_true.clone();
        let mut rv = rv_true.clone();
        for idx in 0..npts {
            if rmask[idx] != 0 {
                ru[idx] = f64::NAN;
                rv[idx] = f64::NAN;
            }
        }
        let r_infos = reduced_gaussian_fill_uv_batch(
            &mut ru,
            &mut rv,
            None,
            None,
            1,
            &pl,
            &r_colat,
            None,
            &GridFillOptions {
                method: FillMethod::Blend {
                    alpha: 0.5,
                    length_scale_rad: 0.08,
                },
                ..Default::default()
            },
        )
        .unwrap();
        assert!(r_infos[0].converged);
        assert!(ru.iter().all(|v| v.is_finite()) && rv.iter().all(|v| v.is_finite()));
        let mut r_polar_err = 0.0_f64;
        for i in 0..pl[0] {
            let err = ((ru[i] - ru_true[i]).powi(2) + (rv[i] - rv_true[i]).powi(2)).sqrt();
            r_polar_err = r_polar_err.max(err);
        }
        assert!(r_polar_err < 2.0, "reduced polar err={r_polar_err}");

        // Reduced scalar all 4 methods + f32
        let plan_r = ReducedGridFillPlan::new(&pl, &r_colat, &rmask).unwrap();
        for method in [
            FillMethod::Harmonic,
            FillMethod::Screened {
                length_scale_rad: 0.3,
            },
            FillMethod::Biharmonic,
            FillMethod::Blend {
                alpha: 0.5,
                length_scale_rad: 0.05,
            },
        ] {
            let mut s_f32: Vec<f32> = ru_true.iter().map(|&v| v as f32).collect();
            for (dst, &m) in s_f32.iter_mut().zip(rmask.iter()) {
                if m != 0 {
                    *dst = f32::NAN;
                }
            }
            let info = plan_r
                .fill_slice(
                    &mut s_f32,
                    &GridFillOptions {
                        method,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert!(info.converged, "reduced method {method:?} info={info:?}");
            assert!(s_f32.iter().all(|v| v.is_finite()));
        }

        // Legacy reduced batch parity check
        let mut leg: Vec<f64> = vec![15.0_f64; npts];
        for (dst, &m) in leg.iter_mut().zip(rmask.iter()) {
            if m != 0 {
                *dst = f64::NAN;
            }
        }
        let (nit, res) = reduced_gaussian_poisson_fill_batch(
            &mut leg,
            None,
            1,
            &pl,
            &r_colat,
            &SphericalOptions::default(),
        )
        .unwrap();
        assert!(nit[0] > 0 && res[0] <= 1e-5);
        for &v in &leg {
            assert!((v - 15.0).abs() < 1e-5);
        }

        // Batch `reduced_gaussian_fill_batch` on 2 slices
        let mut rbatch = vec![10.0_f64; 2 * npts];
        for k in 0..2 {
            for (idx, &m) in rmask.iter().enumerate() {
                if m != 0 {
                    rbatch[k * npts + idx] = f64::NAN;
                }
            }
        }
        let binfos = reduced_gaussian_fill_batch(
            &mut rbatch,
            None,
            2,
            &pl,
            &r_colat,
            &GridFillOptions::default(),
        )
        .unwrap();
        assert_eq!(binfos.len(), 2);
        assert!(binfos.iter().all(|i| i.converged));
    }
}

