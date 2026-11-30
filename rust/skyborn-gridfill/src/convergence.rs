//! Dynamic convergence criteria, BFS gap-radius transform, and scale-invariant stopping utilities.

use std::collections::VecDeque;

use crate::{FillMethod, MaxIterSpec, ToleranceSpec};

/// Compute the `O(N)` multi-source BFS geodesic hop distance (`D_max`) from valid cells
/// (`mask == 0`) to masked cells (`mask != 0`) on a 2D `(nlat, nlon)` grid.
///
/// Masked cells directly 4-adjacent to at least one valid cell have distance `1`.
/// Returns `0` when there are no masked cells, and `max(nlat, nlon) as u32` when all
/// cells are masked.
pub fn compute_gap_radius_2d(mask: &[i32], nlat: usize, nlon: usize, cyclic: bool) -> u32 {
    let total = nlat.saturating_mul(nlon);
    if nlat == 0 || nlon == 0 || mask.len() < total {
        return 0;
    }

    let mut dist = vec![u32::MAX; total];
    let mut queue = VecDeque::new();
    let mut n_missing = 0usize;

    for i in 0..nlat {
        let row_off = i * nlon;
        for j in 0..nlon {
            let idx = row_off + j;
            if mask[idx] == 0 {
                dist[idx] = 0;
                continue;
            }
            n_missing += 1;
            let adj_valid = (i > 0 && mask[(i - 1) * nlon + j] == 0)
                || (i + 1 < nlat && mask[(i + 1) * nlon + j] == 0)
                || (if j > 0 {
                    mask[row_off + j - 1] == 0
                } else {
                    cyclic && mask[row_off + nlon - 1] == 0
                })
                || (if j + 1 < nlon {
                    mask[row_off + j + 1] == 0
                } else {
                    cyclic && mask[row_off] == 0
                });
            if adj_valid {
                dist[idx] = 1;
                queue.push_back(idx);
            }
        }
    }

    if n_missing == 0 {
        return 0;
    }
    if queue.is_empty() {
        return nlat.max(nlon) as u32;
    }

    let mut max_d = 1_u32;
    while let Some(idx) = queue.pop_front() {
        let d = dist[idx];
        if d > max_d {
            max_d = d;
        }
        let next_d = d + 1;
        let i = idx / nlon;
        let j = idx % nlon;
        let row_off = i * nlon;

        if i > 0 {
            let n_idx = (i - 1) * nlon + j;
            if dist[n_idx] == u32::MAX {
                dist[n_idx] = next_d;
                queue.push_back(n_idx);
            }
        }
        if i + 1 < nlat {
            let s_idx = (i + 1) * nlon + j;
            if dist[s_idx] == u32::MAX {
                dist[s_idx] = next_d;
                queue.push_back(s_idx);
            }
        }
        if j > 0 {
            let w_idx = row_off + j - 1;
            if dist[w_idx] == u32::MAX {
                dist[w_idx] = next_d;
                queue.push_back(w_idx);
            }
        } else if cyclic {
            let w_idx = row_off + nlon - 1;
            if dist[w_idx] == u32::MAX {
                dist[w_idx] = next_d;
                queue.push_back(w_idx);
            }
        }
        if j + 1 < nlon {
            let e_idx = row_off + j + 1;
            if dist[e_idx] == u32::MAX {
                dist[e_idx] = next_d;
                queue.push_back(e_idx);
            }
        } else if cyclic {
            let e_idx = row_off;
            if dist[e_idx] == u32::MAX {
                dist[e_idx] = next_d;
                queue.push_back(e_idx);
            }
        }
    }

    max_d
}

#[inline]
pub(crate) fn angular_pair_indices(
    i: usize,
    n_cur: usize,
    n_adj: usize,
    adj_off: usize,
) -> (usize, usize, f64) {
    let u = (i as f64) * (n_adj as f64) / (n_cur as f64);
    let fl = u.floor();
    let alpha = u - fl;
    let i0 = (fl as usize) % n_adj;
    let i1 = (i0 + 1) % n_adj;
    (adj_off + i0, adj_off + i1, alpha)
}

/// Compute the `O(N)` multi-source BFS geodesic hop distance (`D_max`) from valid cells
/// (`mask == 0`) to masked cells (`mask != 0`) on a packed reduced Gaussian grid `pl`.
///
/// Returns `0` when there are no masked cells (or invalid inputs), and `max(nlat, max(pl)) as u32`
/// when all cells are masked.
pub fn compute_gap_radius_reduced(mask: &[i32], pl: &[usize]) -> u32 {
    let nlat = pl.len();
    if nlat < 3 || pl.iter().any(|&p| p < 3) {
        return 0;
    }
    let mut offsets = Vec::with_capacity(nlat + 1);
    offsets.push(0usize);
    let mut npoints = 0usize;
    for &p in pl {
        npoints += p;
        offsets.push(npoints);
    }
    if npoints == 0 || mask.len() < npoints {
        return 0;
    }

    let mut ring_of = vec![0usize; npoints];
    for j in 0..nlat {
        for idx in offsets[j]..offsets[j + 1] {
            ring_of[idx] = j;
        }
    }

    let mut dist = vec![u32::MAX; npoints];
    let mut queue = VecDeque::new();
    let mut n_missing = 0usize;

    let visit_adj_ring =
        |j_cur: usize, i_cur: usize, j_adj: usize, f: &mut dyn FnMut(usize)| {
            let n_cur = pl[j_cur];
            let n_adj = pl[j_adj];
            let off_adj = offsets[j_adj];
            let (a0, a1, _) = angular_pair_indices(i_cur, n_cur, n_adj, off_adj);
            f(a0);
            f(a1);
            // Also check reverse neighbors on `j_adj` whose stencil points to `(j_cur, i_cur)`.
            let delta = ((n_adj + n_cur - 1) / n_cur + 1) as isize;
            let k_center = ((i_cur * n_adj) / n_cur) as isize;
            for d in -delta..=delta {
                let k = (k_center + d).rem_euclid(n_adj as isize) as usize;
                let (r0, r1, _) = angular_pair_indices(k, n_adj, n_cur, 0);
                if r0 == i_cur || r1 == i_cur {
                    f(off_adj + k);
                }
            }
        };

    for j in 0..nlat {
        let n_cur = pl[j];
        let off = offsets[j];
        for i in 0..n_cur {
            let idx = off + i;
            if mask[idx] == 0 {
                dist[idx] = 0;
                continue;
            }
            n_missing += 1;
            let w_idx = off + if i == 0 { n_cur - 1 } else { i - 1 };
            let e_idx = off + if i + 1 == n_cur { 0 } else { i + 1 };
            let mut adj_valid = mask[w_idx] == 0 || mask[e_idx] == 0;
            if !adj_valid && j > 0 {
                visit_adj_ring(j, i, j - 1, &mut |nbr| {
                    if mask[nbr] == 0 {
                        adj_valid = true;
                    }
                });
            }
            if !adj_valid && j + 1 < nlat {
                visit_adj_ring(j, i, j + 1, &mut |nbr| {
                    if mask[nbr] == 0 {
                        adj_valid = true;
                    }
                });
            }
            if adj_valid {
                dist[idx] = 1;
                queue.push_back(idx);
            }
        }
    }

    if n_missing == 0 {
        return 0;
    }
    if queue.is_empty() {
        let max_pl = pl.iter().copied().max().unwrap_or(0);
        return nlat.max(max_pl) as u32;
    }

    let mut max_d = 1_u32;
    while let Some(idx) = queue.pop_front() {
        let d = dist[idx];
        if d > max_d {
            max_d = d;
        }
        let next_d = d + 1;
        let j = ring_of[idx];
        let off = offsets[j];
        let n_cur = pl[j];
        let i = idx - off;

        let w_idx = off + if i == 0 { n_cur - 1 } else { i - 1 };
        if dist[w_idx] == u32::MAX {
            dist[w_idx] = next_d;
            queue.push_back(w_idx);
        }
        let e_idx = off + if i + 1 == n_cur { 0 } else { i + 1 };
        if dist[e_idx] == u32::MAX {
            dist[e_idx] = next_d;
            queue.push_back(e_idx);
        }
        if j > 0 {
            visit_adj_ring(j, i, j - 1, &mut |nbr| {
                if dist[nbr] == u32::MAX {
                    dist[nbr] = next_d;
                    queue.push_back(nbr);
                }
            });
        }
        if j + 1 < nlat {
            visit_adj_ring(j, i, j + 1, &mut |nbr| {
                if dist[nbr] == u32::MAX {
                    dist[nbr] = next_d;
                    queue.push_back(nbr);
                }
            });
        }
    }

    max_d
}

/// Dynamic Chebyshev-optimal SOR relaxation factor `omega*(D_max)` capped at `1.98`.
#[inline]
pub fn optimal_sor_omega(gap_radius: u32) -> f64 {
    if gap_radius == 0 {
        return 1.0;
    }
    let w = (2_u64 * (gap_radius as u64)).max(2) as f64;
    let mu = (std::f64::consts::PI / (w + 1.0)).cos();
    let denom = 1.0 + (1.0 - mu * mu).max(0.0).sqrt();
    (2.0 / denom).min(1.98)
}

/// Young's theoretical asymptotic spectral radius `rho(omega, D_max)` for consistent SOR.
#[inline]
pub fn theoretical_sor_rho(omega: f64, gap_radius: u32) -> f64 {
    let w = (2_u64 * (gap_radius.max(1) as u64)).max(2) as f64;
    let mu = (std::f64::consts::PI / (w + 1.0)).cos();
    let om_mu = omega * mu;
    let disc = om_mu * om_mu - 4.0 * (omega - 1.0);
    if disc <= 0.0 {
        (omega - 1.0).abs().min(0.999)
    } else {
        let root = 0.5 * (om_mu + disc.sqrt());
        (root * root).clamp(0.05, 0.999)
    }
}

/// Dynamic iteration cap for RB/multi-color SOR scaling with `D_max` and `-log10(rtol)`.
#[inline]
pub fn dynamic_max_iter_sor(gap_radius: u32, rtol: f64) -> u32 {
    let p = (-rtol.clamp(1e-14, 1e-1).log10()).max(1.0);
    let d = gap_radius.max(4) as f64;
    let raw = (12.0 * p * d).ceil();
    (raw as u32).clamp(400, 30_000)
}

/// Dynamic iteration cap for 2nd-order PCG scaling with `D_max`.
#[inline]
pub fn dynamic_max_iter_pcg(gap_radius: u32) -> u32 {
    let d = gap_radius.max(4);
    (15 * d + 200).clamp(300, 20_000)
}

#[inline]
pub(crate) fn dynamic_max_iter_for_method(
    method: FillMethod,
    gap_radius: u32,
    rtol: f64,
    is_pcg: bool,
) -> u32 {
    if !is_pcg {
        return dynamic_max_iter_sor(gap_radius, rtol);
    }
    let p = (-rtol.clamp(1e-14, 1e-1).log10()).max(1.0);
    let d = gap_radius.max(4) as f64;
    match method {
        FillMethod::Harmonic | FillMethod::Screened { .. } => {
            let raw = (3.0 * p * d + 200.0).ceil() as u32;
            raw.max(dynamic_max_iter_pcg(gap_radius)).clamp(300, 20_000)
        }
        FillMethod::Biharmonic | FillMethod::Blend { .. } => {
            let raw = ((20.0 * p * d).max(5.0 * p * d * d) + 600.0).ceil() as u32;
            raw.clamp(600, 40_000)
        }
    }
}

/// Compute scale-invariant field scale (`valid_std.max(1e-12 * max_abs).max(1e-30)`),
/// with clean fallback for constant fields (`max_abs` or `1.0`).
pub(crate) fn compute_field_scale(grid: &[f64], mask: &[i32]) -> (f64, usize) {
    let mut count = 0usize;
    let mut sum = 0.0_f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;

    for (&v, &m) in grid.iter().zip(mask.iter()) {
        if m == 0 && v.is_finite() {
            count += 1;
            sum += v;
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }

    if count == 0 {
        return (1.0, 0);
    }

    let mean = sum / (count as f64);
    let mut var_sum = 0.0_f64;
    for (&v, &m) in grid.iter().zip(mask.iter()) {
        if m == 0 && v.is_finite() {
            let diff = v - mean;
            var_sum += diff * diff;
        }
    }
    let valid_std = (var_sum / (count as f64)).sqrt();
    let max_abs = min_v.abs().max(max_v.abs());
    let valid_range = max_v - min_v;

    let scale = if valid_range <= 1e-14 * max_abs.max(1e-30) {
        if max_abs > 0.0 {
            max_abs
        } else {
            1.0
        }
    } else {
        valid_std.max(1e-12 * max_abs).max(1e-30)
    };
    (scale, count)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvedTolerance {
    pub rtol: f64,
    pub atol: f64,
    pub is_absolute: bool,
}

pub(crate) fn resolve_tolerance(tol: ToleranceSpec, scale: f64) -> Result<ResolvedTolerance, String> {
    match tol {
        ToleranceSpec::Auto => {
            let rtol = 1e-5;
            Ok(ResolvedTolerance {
                rtol,
                atol: rtol * scale,
                is_absolute: false,
            })
        }
        ToleranceSpec::Relative(r) => {
            if !r.is_finite() || r <= 0.0 {
                return Err(format!("relative tolerance must be finite and > 0, got {r}"));
            }
            Ok(ResolvedTolerance {
                rtol: r,
                atol: r * scale,
                is_absolute: false,
            })
        }
        ToleranceSpec::Absolute(a) => {
            if !a.is_finite() || a < 0.0 {
                return Err(format!("absolute tolerance must be finite and >= 0, got {a}"));
            }
            Ok(ResolvedTolerance {
                rtol: (a / scale).clamp(1e-14, 1e-1),
                atol: a,
                is_absolute: true,
            })
        }
    }
}

pub(crate) fn resolve_max_iter(
    spec: MaxIterSpec,
    method: FillMethod,
    gap_radius: u32,
    rtol: f64,
    is_pcg: bool,
) -> u32 {
    match spec {
        MaxIterSpec::Auto => dynamic_max_iter_for_method(method, gap_radius, rtol, is_pcg),
        MaxIterSpec::Fixed(n) => n,
    }
}

/// Young a-posteriori algebraic error estimator using an `m = 8` step l2 geometric mean
/// of update norms clamped against `rho_theory(omega, gap_radius)`.
pub(crate) struct YoungEstimator {
    hist: [f64; 8],
    rho_th: f64,
}

impl YoungEstimator {
    pub(crate) fn new(omega: f64, gap_radius: u32) -> Self {
        Self {
            hist: [0.0; 8],
            rho_th: theoretical_sor_rho(omega, gap_radius),
        }
    }

    #[inline]
    pub(crate) fn update(&mut self, iter_1based: u32, du_inf: f64, du_l2: f64) -> f64 {
        if du_inf == 0.0 || du_l2 == 0.0 {
            return 0.0;
        }
        let slot = ((iter_1based as usize) - 1) % 8;
        let prev = self.hist[slot];
        self.hist[slot] = du_l2;

        let rho_hat = if iter_1based <= 8 || prev <= 0.0 {
            self.rho_th
        } else {
            let rho_raw = (du_l2 / prev).powf(1.0 / 8.0);
            rho_raw.clamp(0.5 * self.rho_th, self.rho_th)
        };
        (rho_hat / (1.0 - rho_hat)) * du_inf
    }
}
