//! Spherical-metric conservative solver and reusable [`ReducedGridFillPlan`]
//! on packed ECMWF-style reduced Gaussian grids (`pl[j]`, e.g. `O80`–`O1280`, `N320`).

use std::collections::HashMap;

use rayon::prelude::*;

use crate::convergence::{
    angular_pair_indices, compute_field_scale, compute_gap_radius_reduced, optimal_sor_omega,
    resolve_max_iter, resolve_tolerance, ResolvedTolerance, YoungEstimator,
};
use crate::spherical::SphericalOptions;
use crate::{
    cartesian_to_uv, compute_spherical_ring_metrics, compute_zonal_background_reduced,
    global_valid_mean, initialize_ring_values, uv_to_cartesian, FillMethod, GridFillFloat,
    GridFillInfo, GridFillOptions, InitMode, SphericalRingMetrics, PAR_WORK_THRESHOLD,
};

/// Precompiled neighbor indices & normalized spherical weights for one missing reduced-grid point.
#[derive(Clone, Copy)]
struct ReducedNode {
    idx: usize,
    row: usize,
    w_idx: usize,
    e_idx: usize,
    n0: usize,
    n1: usize,
    s0: usize,
    s1: usize,
    wew: f64,
    wn0: f64,
    wn1: f64,
    ws0: f64,
    ws1: f64,
}

/// Physical Laplacian stencil at one active cell `q in M union B_1`.
#[derive(Clone, Copy)]
struct ActiveLapStencil {
    idx: usize,
    area: f64,
    diag_c: f64,
    nbr_idx: [usize; 6],
    nbr_c: [f64; 6],
    n_nbr: usize,
}

/// Reusable precomputed solver plan for a packed reduced Gaussian grid `(pl, colat_rad, mask)`.
///
/// Precomputes `ReducedNode` neighbor connectivity, BFS gap radius `D_max`, greedy multi-color
/// SOR schedule, symmetric M-matrix graph Laplacian `K_sym` (for `Harmonic`/`Screened` PCG and
/// `Blend`), and exact matrix-free variational `L^T A L` stencils (for `Biharmonic` and `Blend`).
pub struct ReducedGridFillPlan {
    nlat: usize,
    npoints: usize,
    pl: Vec<usize>,
    offsets: Vec<usize>,
    colat_rad: Vec<f64>,
    mask: Vec<i32>,
    metrics: SphericalRingMetrics,
    area_full: Vec<f64>,
    gap_radius: u32,
    n_missing: usize,
    missing_cells: Vec<usize>,
    cell_to_missing: Vec<usize>,
    nodes: Vec<ReducedNode>,
    // Greedy graph-colored buckets of `ReducedNode` (typically <= 4-6 buckets, conflict-free within each).
    color_buckets: Vec<Vec<ReducedNode>>,
    // Symmetric M-matrix CSR over `0..n_missing` for `K_sym`:
    // `ksym_diag[m]` = sum of all incident weights (to masked + valid neighbors).
    // `ksym_row_ptr`..`ksym_col` stores `(nbr_grid_idx, weight)` for every neighbor (masked or valid).
    ksym_diag: Vec<f64>,
    ksym_row_ptr: Vec<usize>,
    ksym_nbr_idx: Vec<usize>,
    ksym_nbr_w: Vec<f64>,
    // Active cells `M union B_1` for `L^T A L`.
    active_stencils: Vec<ActiveLapStencil>,
    diag_bih: Vec<f64>,
}

fn build_reduced_node(
    j: usize,
    i: usize,
    pl: &[usize],
    offsets: &[usize],
    metrics: &SphericalRingMetrics,
) -> ReducedNode {
    let nlat = pl.len();
    let row_nlon = pl[j];
    let off = offsets[j];
    let idx = off + i;

    if metrics.is_pole[j] {
        let adj_j = if j == 0 { 1 } else { nlat - 2 };
        let (n0, n1, alpha) = angular_pair_indices(i, row_nlon, pl[adj_j], offsets[adj_j]);
        return ReducedNode {
            idx,
            row: j,
            w_idx: idx,
            e_idx: idx,
            n0,
            n1,
            s0: idx,
            s1: idx,
            wew: 0.0,
            wn0: 1.0 - alpha,
            wn1: alpha,
            ws0: 0.0,
            ws1: 0.0,
        };
    }

    let w_i = if i == 0 { row_nlon - 1 } else { i - 1 };
    let e_i = if i + 1 == row_nlon { 0 } else { i + 1 };
    let (n0, n1, wn0, wn1) = if j > 0 {
        let (a0, a1, alpha) = angular_pair_indices(i, row_nlon, pl[j - 1], offsets[j - 1]);
        (a0, a1, metrics.cn[j] * (1.0 - alpha), metrics.cn[j] * alpha)
    } else {
        (idx, idx, 0.0, 0.0)
    };
    let (s0, s1, ws0, ws1) = if j + 1 < nlat {
        let (b0, b1, beta) = angular_pair_indices(i, row_nlon, pl[j + 1], offsets[j + 1]);
        (b0, b1, metrics.cs[j] * (1.0 - beta), metrics.cs[j] * beta)
    } else {
        (idx, idx, 0.0, 0.0)
    };

    ReducedNode {
        idx,
        row: j,
        w_idx: off + w_i,
        e_idx: off + e_i,
        n0,
        n1,
        s0,
        s1,
        wew: metrics.cew[j],
        wn0,
        wn1,
        ws0,
        ws1,
    }
}

impl ReducedGridFillPlan {
    /// Build a reusable solver plan for packed reduced Gaussian grid `(pl, colat_rad, mask)`.
    pub fn new(pl: &[usize], colat_rad: &[f64], mask: &[i32]) -> Result<Self, String> {
        let nlat = pl.len();
        if nlat < 3 {
            return Err("Reduced Gaussian gridfill requires nlat >= 3".to_string());
        }
        let metrics = compute_spherical_ring_metrics(colat_rad, pl)?;

        let mut offsets = Vec::with_capacity(nlat + 1);
        offsets.push(0usize);
        let mut npoints = 0usize;
        for &p in pl {
            npoints += p;
            offsets.push(npoints);
        }
        if mask.len() < npoints {
            return Err(format!(
                "mask length {} is shorter than sum(pl) ({npoints})",
                mask.len()
            ));
        }
        let norm_mask: Vec<i32> = mask[..npoints]
            .iter()
            .map(|&m| i32::from(m != 0))
            .collect();
        let gap_radius = compute_gap_radius_reduced(&norm_mask, pl);

        let mut area_full = Vec::with_capacity(nlat);
        let mut k_scale = Vec::with_capacity(nlat);
        for j in 0..nlat {
            let dlam = 2.0 * std::f64::consts::PI / (pl[j] as f64);
            area_full.push((metrics.area[j] * dlam).max(1e-18));
            k_scale.push(metrics.diag_harm[j] * dlam);
        }

        let mut missing_cells = Vec::new();
        let mut cell_to_missing = vec![usize::MAX; npoints];
        let mut nodes = Vec::new();
        for j in 0..nlat {
            let row_nlon = pl[j];
            let off = offsets[j];
            for i in 0..row_nlon {
                let idx = off + i;
                if norm_mask[idx] == 0 {
                    continue;
                }
                let m_id = missing_cells.len();
                missing_cells.push(idx);
                cell_to_missing[idx] = m_id;
                nodes.push(build_reduced_node(j, i, pl, &offsets, &metrics));
            }
        }
        let n_missing = missing_cells.len();

        // Build undirected adjacency among masked nodes for greedy graph coloring,
        // and build symmetric M-matrix `K_sym` weights for all masked nodes.
        let mut sor_adj: Vec<Vec<usize>> = vec![Vec::new(); n_missing];
        let mut sym_edges: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n_missing];
        let mut ring_of = vec![0usize; npoints];
        for j in 0..nlat {
            for idx in offsets[j]..offsets[j + 1] {
                ring_of[idx] = j;
            }
        }

        let add_half_edge =
            |u_m: usize,
             v_idx: usize,
             w_uv: f64,
             sym_edges: &mut [HashMap<usize, f64>],
             sor_adj: &mut [Vec<usize>]| {
                if w_uv <= 0.0 || v_idx == missing_cells[u_m] {
                    return;
                }
                *sym_edges[u_m].entry(v_idx).or_insert(0.0) += 0.5 * w_uv;
                let v_m = cell_to_missing[v_idx];
                if v_m < n_missing {
                    sor_adj[u_m].push(v_m);
                    sor_adj[v_m].push(u_m);
                    *sym_edges[v_m].entry(missing_cells[u_m]).or_insert(0.0) += 0.5 * w_uv;
                }
            };

        for (u_m, node) in nodes.iter().enumerate() {
            let ks = k_scale[node.row];
            if node.wew > 0.0 {
                add_half_edge(u_m, node.w_idx, ks * node.wew, &mut sym_edges, &mut sor_adj);
                add_half_edge(u_m, node.e_idx, ks * node.wew, &mut sym_edges, &mut sor_adj);
            }
            if node.wn0 > 0.0 {
                add_half_edge(u_m, node.n0, ks * node.wn0, &mut sym_edges, &mut sor_adj);
            }
            if node.wn1 > 0.0 {
                add_half_edge(u_m, node.n1, ks * node.wn1, &mut sym_edges, &mut sor_adj);
            }
            if node.ws0 > 0.0 {
                add_half_edge(u_m, node.s0, ks * node.ws0, &mut sym_edges, &mut sor_adj);
            }
            if node.ws1 > 0.0 {
                add_half_edge(u_m, node.s1, ks * node.ws1, &mut sym_edges, &mut sor_adj);
            }
        }

        // Add reverse contributions from valid boundary cells `q in B_1` into `sym_edges` so
        // `K_sym` has identical symmetric weights `0.5 * (K_{pq} + K_{qp})` at `M-V` boundaries too!
        let mut is_active = vec![false; npoints];
        for &idx in &missing_cells {
            is_active[idx] = true;
        }
        for node in &nodes {
            for &nbr in &[node.w_idx, node.e_idx, node.n0, node.n1, node.s0, node.s1] {
                is_active[nbr] = true;
            }
        }
        // Any valid cell `q` whose forward stencil touches any `p in M` is also in `B_1` (`active`).
        for j in 0..nlat {
            let row_nlon = pl[j];
            let off = offsets[j];
            for i in 0..row_nlon {
                let q_idx = off + i;
                if norm_mask[q_idx] != 0 {
                    continue;
                }
                let q_node = build_reduced_node(j, i, pl, &offsets, &metrics);
                let ks_q = k_scale[j];
                let pairs = [
                    (q_node.w_idx, ks_q * q_node.wew),
                    (q_node.e_idx, ks_q * q_node.wew),
                    (q_node.n0, ks_q * q_node.wn0),
                    (q_node.n1, ks_q * q_node.wn1),
                    (q_node.s0, ks_q * q_node.ws0),
                    (q_node.s1, ks_q * q_node.ws1),
                ];
                for &(p_idx, w_qp) in &pairs {
                    if w_qp > 0.0 && p_idx != q_idx {
                        let p_m = cell_to_missing[p_idx];
                        if p_m < n_missing {
                            is_active[q_idx] = true;
                            *sym_edges[p_m].entry(q_idx).or_insert(0.0) += 0.5 * w_qp;
                        }
                    }
                }
            }
        }

        // Greedy graph coloring over `sor_adj`.
        let mut colors = vec![usize::MAX; n_missing];
        let mut max_color = 0usize;
        let mut used = Vec::new();
        for u in 0..n_missing {
            used.clear();
            for &v in &sor_adj[u] {
                if colors[v] != usize::MAX {
                    used.push(colors[v]);
                }
            }
            let mut c = 0usize;
            while used.contains(&c) {
                c += 1;
            }
            colors[u] = c;
            if c > max_color {
                max_color = c;
            }
        }
        let n_colors = if n_missing == 0 { 0 } else { max_color + 1 };
        let mut color_buckets = vec![Vec::new(); n_colors];
        for (u, &c) in colors.iter().enumerate() {
            color_buckets[c].push(nodes[u]);
        }

        // Flatten `K_sym` into CSR.
        let mut ksym_diag = vec![0.0_f64; n_missing];
        let mut ksym_row_ptr = Vec::with_capacity(n_missing + 1);
        let mut ksym_nbr_idx = Vec::new();
        let mut ksym_nbr_w = Vec::new();
        ksym_row_ptr.push(0usize);
        for m_id in 0..n_missing {
            let mut entries: Vec<(usize, f64)> = sym_edges[m_id]
                .iter()
                .map(|(&idx, &w)| (idx, w))
                .collect();
            entries.sort_unstable_by_key(|&(idx, _)| idx);
            let mut diag = 0.0_f64;
            for (nbr_idx, w) in entries {
                diag += w;
                ksym_nbr_idx.push(nbr_idx);
                ksym_nbr_w.push(w);
            }
            ksym_diag[m_id] = diag.max(1e-30);
            ksym_row_ptr.push(ksym_nbr_idx.len());
        }

        // Build `active_stencils` for `L_red^T A L_red` and compute exact `diag_bih`.
        let mut active_stencils = Vec::new();
        let mut diag_bih = vec![0.0_f64; n_missing];
        for (q_idx, &flag) in is_active.iter().enumerate() {
            if !flag {
                continue;
            }
            let j = ring_of[q_idx];
            let i = q_idx - offsets[j];
            let q_node = build_reduced_node(j, i, pl, &offsets, &metrics);
            let d_phys = metrics.diag_harm[j] / metrics.area[j];
            let area_q = area_full[j];

            let mut nbr_idx = [0usize; 6];
            let mut nbr_c = [0.0_f64; 6];
            let mut n_nbr = 0usize;

            let raw = [
                (q_node.w_idx, d_phys * q_node.wew),
                (q_node.e_idx, d_phys * q_node.wew),
                (q_node.n0, d_phys * q_node.wn0),
                (q_node.n1, d_phys * q_node.wn1),
                (q_node.s0, d_phys * q_node.ws0),
                (q_node.s1, d_phys * q_node.ws1),
            ];
            for &(r_idx, c_qr) in &raw {
                if c_qr > 0.0 && r_idx != q_idx {
                    // Merge duplicate index if e.g. n0 == n1 or w == e.
                    let mut merged = false;
                    for k in 0..n_nbr {
                        if nbr_idx[k] == r_idx {
                            nbr_c[k] += c_qr;
                            merged = true;
                            break;
                        }
                    }
                    if !merged {
                        nbr_idx[n_nbr] = r_idx;
                        nbr_c[n_nbr] = c_qr;
                        n_nbr += 1;
                    }
                }
            }

            if cell_to_missing[q_idx] < n_missing {
                let m_q = cell_to_missing[q_idx];
                diag_bih[m_q] += area_q * d_phys * d_phys;
            }
            for k in 0..n_nbr {
                let r_m = cell_to_missing[nbr_idx[k]];
                if r_m < n_missing {
                    diag_bih[r_m] += area_q * nbr_c[k] * nbr_c[k];
                }
            }

            active_stencils.push(ActiveLapStencil {
                idx: q_idx,
                area: area_q,
                diag_c: d_phys,
                nbr_idx,
                nbr_c,
                n_nbr,
            });
        }
        for d in &mut diag_bih {
            *d = (*d).max(1e-30);
        }

        Ok(Self {
            nlat,
            npoints,
            pl: pl.to_vec(),
            offsets,
            colat_rad: colat_rad.to_vec(),
            mask: norm_mask,
            metrics,
            area_full,
            gap_radius,
            n_missing,
            missing_cells,
            cell_to_missing,
            nodes,
            color_buckets,
            ksym_diag,
            ksym_row_ptr,
            ksym_nbr_idx,
            ksym_nbr_w,
            active_stencils,
            diag_bih,
        })
    }

    /// Number of latitude rings.
    pub fn nlat(&self) -> usize {
        self.nlat
    }

    /// Total number of packed grid points `sum(pl)`.
    pub fn npoints(&self) -> usize {
        self.npoints
    }

    /// Longitudes per latitude ring (`pl`).
    pub fn pl(&self) -> &[usize] {
        &self.pl
    }

    /// Colatitudes in radians.
    pub fn colat_rad(&self) -> &[f64] {
        &self.colat_rad
    }

    /// Normalized 0/1 mask (`sum(pl)`).
    pub fn mask(&self) -> &[i32] {
        &self.mask
    }

    /// Precomputed BFS gap radius `D_max`.
    pub fn gap_radius(&self) -> u32 {
        self.gap_radius
    }

    /// Number of masked points in this plan.
    pub fn n_missing(&self) -> usize {
        self.n_missing
    }

    fn validate_options(&self, opts: &GridFillOptions) -> Result<(), String> {
        opts.method.validate()?;
        if let Some(om) = opts.omega {
            if !om.is_finite() || om <= 0.0 || om >= 2.0 {
                return Err(format!("relaxation parameter omega must lie in (0, 2), got {om}"));
            }
        }
        Ok(())
    }

    /// Fill a single packed `(sum(pl),)` reduced Gaussian slice in-place.
    pub fn fill_slice<T: GridFillFloat>(
        &self,
        grid: &mut [T],
        opts: &GridFillOptions,
    ) -> Result<GridFillInfo, String> {
        self.validate_options(opts)?;
        if grid.len() < self.npoints {
            return Err("grid buffer shorter than sum(pl)".to_string());
        }
        if self.n_missing == 0 {
            return Ok(GridFillInfo::empty());
        }
        let mut work: Vec<f64> = grid[..self.npoints].iter().map(|v| v.to_f64()).collect();
        let info = self.solve_work_slice(&mut work, opts)?;
        for &idx in &self.missing_cells {
            grid[idx] = T::from_f64(work[idx]);
        }
        Ok(info)
    }

    /// Fill a C-order `(nt, sum(pl))` batch sharing this plan's mask in parallel.
    pub fn fill_batch<T: GridFillFloat>(
        &self,
        grids: &mut [T],
        nt: usize,
        opts: &GridFillOptions,
    ) -> Result<Vec<GridFillInfo>, String> {
        self.validate_options(opts)?;
        if grids.len() < nt * self.npoints {
            return Err("grids buffer shorter than nt * sum(pl)".to_string());
        }
        if nt == 0 {
            return Ok(Vec::new());
        }
        if self.n_missing == 0 {
            return Ok(vec![GridFillInfo::empty(); nt]);
        }

        let mut infos = vec![GridFillInfo::empty(); nt];
        if nt >= 2 && nt * self.npoints >= PAR_WORK_THRESHOLD {
            let results: Vec<Result<GridFillInfo, String>> = grids[..nt * self.npoints]
                .par_chunks_mut(self.npoints)
                .map(|g_slice| {
                    let mut work: Vec<f64> = g_slice.iter().map(|v| v.to_f64()).collect();
                    let info = self.solve_work_slice(&mut work, opts)?;
                    for &idx in &self.missing_cells {
                        g_slice[idx] = T::from_f64(work[idx]);
                    }
                    Ok(info)
                })
                .collect();
            for (dst, res) in infos.iter_mut().zip(results) {
                *dst = res?;
            }
        } else {
            for (g_slice, dst) in grids[..nt * self.npoints]
                .chunks_mut(self.npoints)
                .zip(infos.iter_mut())
            {
                let mut work: Vec<f64> = g_slice.iter().map(|v| v.to_f64()).collect();
                let info = self.solve_work_slice(&mut work, opts)?;
                for &idx in &self.missing_cells {
                    g_slice[idx] = T::from_f64(work[idx]);
                }
                *dst = info;
            }
        }

        Ok(infos)
    }

    /// Fill a C-order `(nt, sum(pl))` vector wind batch `(u, v)` using 3D Cartesian
    /// `(Vx, Vy, Vz)` embedding followed by tangent projection back onto `(e_lon, e_lat)`.
    ///
    /// If `lon_rad` is `None`, longitudes are computed as `2 * pi * i / pl[j]` on each ring `j`.
    pub fn fill_uv_batch<T: GridFillFloat>(
        &self,
        u: &mut [T],
        v: &mut [T],
        lon_rad: Option<&[f64]>,
        nt: usize,
        opts: &GridFillOptions,
    ) -> Result<Vec<GridFillInfo>, String> {
        self.validate_options(opts)?;
        if let Some(lons) = lon_rad {
            if lons.len() != self.npoints {
                return Err(format!(
                    "lon_rad length {} does not match sum(pl) {}",
                    lons.len(),
                    self.npoints
                ));
            }
        }
        if u.len() < nt * self.npoints || v.len() < nt * self.npoints {
            return Err("u or v buffer shorter than nt * sum(pl)".to_string());
        }
        if nt == 0 {
            return Ok(Vec::new());
        }
        if self.n_missing == 0 {
            return Ok(vec![GridFillInfo::empty(); nt]);
        }

        let mut sin_theta_pt = Vec::with_capacity(self.npoints);
        let mut cos_theta_pt = Vec::with_capacity(self.npoints);
        let mut sin_lon_pt = Vec::with_capacity(self.npoints);
        let mut cos_lon_pt = Vec::with_capacity(self.npoints);

        for j in 0..self.nlat {
            let st = self.colat_rad[j].sin();
            let ct = self.colat_rad[j].cos();
            let p = self.pl[j];
            let off = self.offsets[j];
            for i in 0..p {
                let lam = match lon_rad {
                    Some(lons) => lons[off + i],
                    None => 2.0 * std::f64::consts::PI * (i as f64) / (p as f64),
                };
                sin_theta_pt.push(st);
                cos_theta_pt.push(ct);
                sin_lon_pt.push(lam.sin());
                cos_lon_pt.push(lam.cos());
            }
        }

        let mut cart = vec![0.0_f64; 3 * nt * self.npoints];
        for k in 0..nt {
            let u_k = &u[k * self.npoints..(k + 1) * self.npoints];
            let v_k = &v[k * self.npoints..(k + 1) * self.npoints];
            let base = 3 * k * self.npoints;
            let (vx_slice, rest) = cart[base..base + 3 * self.npoints].split_at_mut(self.npoints);
            let (vy_slice, vz_slice) = rest.split_at_mut(self.npoints);

            for idx in 0..self.npoints {
                if self.mask[idx] == 0 {
                    let (vx, vy, vz) = uv_to_cartesian(
                        u_k[idx].to_f64(),
                        v_k[idx].to_f64(),
                        sin_theta_pt[idx],
                        cos_theta_pt[idx],
                        sin_lon_pt[idx],
                        cos_lon_pt[idx],
                    );
                    vx_slice[idx] = vx;
                    vy_slice[idx] = vy;
                    vz_slice[idx] = vz;
                }
            }
        }

        let comp_infos = self.fill_batch(&mut cart, 3 * nt, opts)?;

        let mut infos = Vec::with_capacity(nt);
        for k in 0..nt {
            let u_k = &mut u[k * self.npoints..(k + 1) * self.npoints];
            let v_k = &mut v[k * self.npoints..(k + 1) * self.npoints];
            let base = 3 * k * self.npoints;
            let vx_slice = &cart[base..base + self.npoints];
            let vy_slice = &cart[base + self.npoints..base + 2 * self.npoints];
            let vz_slice = &cart[base + 2 * self.npoints..base + 3 * self.npoints];

            for &idx in &self.missing_cells {
                let (uu, vv) = cartesian_to_uv(
                    vx_slice[idx],
                    vy_slice[idx],
                    vz_slice[idx],
                    sin_theta_pt[idx],
                    cos_theta_pt[idx],
                    sin_lon_pt[idx],
                    cos_lon_pt[idx],
                );
                u_k[idx] = T::from_f64(uu);
                v_k[idx] = T::from_f64(vv);
            }

            let ix = comp_infos[3 * k];
            let iy = comp_infos[3 * k + 1];
            let iz = comp_infos[3 * k + 2];
            infos.push(GridFillInfo {
                converged: ix.converged && iy.converged && iz.converged,
                n_iter: ix.n_iter.max(iy.n_iter).max(iz.n_iter),
                rel_residual: ix.rel_residual.max(iy.rel_residual).max(iz.rel_residual),
                abs_residual: ix.abs_residual.max(iy.abs_residual).max(iz.abs_residual),
                est_error: ix.est_error.max(iy.est_error).max(iz.est_error),
                gap_radius: self.gap_radius,
                omega_used: ix.omega_used,
                n_missing: self.n_missing,
            });
        }

        Ok(infos)
    }

    fn initialize_work(&self, work: &mut [f64], init_mode: InitMode) -> f64 {
        let global_mean = global_valid_mean(work, &self.mask);
        let fallback = match init_mode {
            InitMode::Constant(v) => v,
            InitMode::ZonalMean | InitMode::ZonalLinear => global_mean,
        };
        let mut seg_s = Vec::new();
        let mut seg_s_val = Vec::new();
        let mut seg_e = Vec::new();
        let mut seg_e_val = Vec::new();
        for j in 0..self.nlat {
            let s = self.offsets[j];
            let e = self.offsets[j + 1];
            initialize_ring_values(
                &mut work[s..e],
                &self.mask[s..e],
                init_mode,
                true,
                fallback,
                &mut seg_s,
                &mut seg_s_val,
                &mut seg_e,
                &mut seg_e_val,
            );
        }
        global_mean
    }

    fn solve_work_slice(
        &self,
        work: &mut [f64],
        opts: &GridFillOptions,
    ) -> Result<GridFillInfo, String> {
        let (scale, n_valid) = compute_field_scale(work, &self.mask);
        let tol = resolve_tolerance(opts.tol, scale)?;
        let global_mean = self.initialize_work(work, opts.init_mode);

        if n_valid == 0 {
            return Ok(GridFillInfo {
                converged: true,
                n_iter: 0,
                rel_residual: 0.0,
                abs_residual: 0.0,
                est_error: 0.0,
                gap_radius: self.gap_radius,
                omega_used: 1.0,
                n_missing: self.n_missing,
            });
        }

        let u_bg = match opts.method {
            FillMethod::Screened { .. } => {
                Some(compute_zonal_background_reduced(
                    work,
                    &self.mask,
                    &self.offsets,
                    global_mean,
                ))
            }
            _ => None,
        };

        let use_sor = matches!(
            opts.method,
            FillMethod::Harmonic | FillMethod::Screened { .. }
        ) && (opts.omega.is_some() || self.gap_radius <= 12);

        if use_sor {
            let inv_l2 = match opts.method {
                FillMethod::Screened { length_scale_rad } => {
                    1.0 / (length_scale_rad * length_scale_rad)
                }
                _ => 0.0,
            };
            let omega = opts
                .omega
                .unwrap_or_else(|| optimal_sor_omega(self.gap_radius));
            let max_iter =
                resolve_max_iter(opts.max_iter, opts.method, self.gap_radius, tol.rtol, false);
            Ok(self.solve_multicolor_sor(
                work,
                omega,
                inv_l2,
                u_bg.as_deref(),
                scale,
                tol,
                max_iter,
            ))
        } else {
            let max_iter =
                resolve_max_iter(opts.max_iter, opts.method, self.gap_radius, tol.rtol, true);
            Ok(self.solve_pcg(work, opts.method, u_bg.as_deref(), scale, tol, max_iter))
        }
    }

    #[inline]
    fn node_target(&self, node: &ReducedNode, work: &[f64], inv_l2: f64, u_bg: Option<&[f64]>) -> f64 {
        let base_target = node.wew * (work[node.w_idx] + work[node.e_idx])
            + node.wn0 * work[node.n0]
            + node.wn1 * work[node.n1]
            + node.ws0 * work[node.s0]
            + node.ws1 * work[node.s1];
        if inv_l2 <= 0.0 {
            return base_target;
        }
        let j = node.row;
        let d_h = self.metrics.diag_harm[j];
        let s_j = self.metrics.area[j] * inv_l2;
        let bg = u_bg.map_or(0.0, |b| b[j]);
        (d_h * base_target + s_j * bg) / (d_h + s_j)
    }

    fn compute_sor_residual(&self, work: &[f64], inv_l2: f64, u_bg: Option<&[f64]>) -> f64 {
        let mut max_res = 0.0_f64;
        for node in &self.nodes {
            let target = self.node_target(node, work, inv_l2, u_bg);
            let r = (target - work[node.idx]).abs();
            if r > max_res {
                max_res = r;
            }
        }
        max_res
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_multicolor_sor(
        &self,
        work: &mut [f64],
        omega: f64,
        inv_l2: f64,
        u_bg: Option<&[f64]>,
        scale: f64,
        tol: ResolvedTolerance,
        max_iter: u32,
    ) -> GridFillInfo {
        let mut young = YoungEstimator::new(omega, self.gap_radius);
        let tol_target = if tol.is_absolute {
            tol.atol
        } else {
            tol.rtol * scale
        };

        let mut iter = 0_u32;
        let mut converged = false;
        let mut est_error = f64::INFINITY;
        let mut abs_residual = f64::INFINITY;

        while iter < max_iter {
            iter += 1;
            let mut du_inf = 0.0_f64;
            let mut du_sq = 0.0_f64;

            for bucket in &self.color_buckets {
                for node in bucket {
                    let target = self.node_target(node, work, inv_l2, u_bg);
                    let cur = work[node.idx];
                    let du = (target - cur) * omega;
                    work[node.idx] = cur + du;
                    let adu = du.abs();
                    if adu > du_inf {
                        du_inf = adu;
                    }
                    du_sq += du * du;
                }
            }

            est_error = young.update(iter, du_inf, du_sq.sqrt());
            if est_error <= tol_target || du_inf == 0.0 {
                abs_residual = self.compute_sor_residual(work, inv_l2, u_bg);
                if abs_residual <= tol_target && est_error <= tol_target {
                    converged = true;
                    break;
                }
            }
        }

        if !converged {
            abs_residual = self.compute_sor_residual(work, inv_l2, u_bg);
            if max_iter == 0 {
                est_error = abs_residual;
            }
        }

        GridFillInfo {
            converged,
            n_iter: iter,
            rel_residual: abs_residual / scale,
            abs_residual,
            est_error,
            gap_radius: self.gap_radius,
            omega_used: omega,
            n_missing: self.n_missing,
        }
    }

    fn apply_ksym(&self, grid: &[f64], out_m: &mut [f64]) {
        for m_id in 0..self.n_missing {
            let u_i = grid[self.missing_cells[m_id]];
            let mut acc = self.ksym_diag[m_id] * u_i;
            let s = self.ksym_row_ptr[m_id];
            let e = self.ksym_row_ptr[m_id + 1];
            for k in s..e {
                acc -= self.ksym_nbr_w[k] * grid[self.ksym_nbr_idx[k]];
            }
            out_m[m_id] = acc;
        }
    }

    fn apply_bih(&self, grid: &[f64], aw_buf: &mut [f64], out_m: &mut [f64]) {
        out_m.fill(0.0);
        for (a_idx, st) in self.active_stencils.iter().enumerate() {
            let mut lap = -st.diag_c * grid[st.idx];
            for k in 0..st.n_nbr {
                lap += st.nbr_c[k] * grid[st.nbr_idx[k]];
            }
            aw_buf[a_idx] = st.area * lap;
        }
        for (a_idx, st) in self.active_stencils.iter().enumerate() {
            let aw = aw_buf[a_idx];
            let m_q = self.cell_to_missing[st.idx];
            if m_q < self.n_missing {
                out_m[m_q] -= st.diag_c * aw;
            }
            for k in 0..st.n_nbr {
                let m_r = self.cell_to_missing[st.nbr_idx[k]];
                if m_r < self.n_missing {
                    out_m[m_r] += st.nbr_c[k] * aw;
                }
            }
        }
    }

    fn solve_pcg(
        &self,
        work: &mut [f64],
        method: FillMethod,
        u_bg: Option<&[f64]>,
        scale: f64,
        tol: ResolvedTolerance,
        max_iter: u32,
    ) -> GridFillInfo {
        let nm = self.n_missing;
        let mut diag_m = vec![0.0_f64; nm];
        let mut b_scr = vec![0.0_f64; nm];
        let mut s_diag = vec![0.0_f64; nm];

        match method {
            FillMethod::Harmonic => {
                diag_m.copy_from_slice(&self.ksym_diag);
            }
            FillMethod::Screened { length_scale_rad } => {
                let inv_l2 = 1.0 / (length_scale_rad * length_scale_rad);
                let bg = u_bg.expect("screened u_bg");
                for m_id in 0..nm {
                    let row = self.nodes[m_id].row;
                    let s_j = self.area_full[row] * inv_l2;
                    s_diag[m_id] = s_j;
                    diag_m[m_id] = (self.ksym_diag[m_id] + s_j).max(1e-30);
                    b_scr[m_id] = s_j * bg[row];
                }
            }
            FillMethod::Biharmonic => {
                diag_m.copy_from_slice(&self.diag_bih);
            }
            FillMethod::Blend {
                alpha,
                length_scale_rad,
            } => {
                let w_h = 1.0 - alpha;
                let w_b = alpha * length_scale_rad * length_scale_rad;
                for m_id in 0..nm {
                    diag_m[m_id] =
                        (w_h * self.ksym_diag[m_id] + w_b * self.diag_bih[m_id]).max(1e-30);
                }
            }
        }

        let mut aw_buf = vec![0.0_f64; self.active_stencils.len()];
        let mut ksym_tmp = vec![0.0_f64; nm];
        let mut p_grid = vec![0.0_f64; self.npoints];
        let mut r_m = vec![0.0_f64; nm];
        let mut z_m = vec![0.0_f64; nm];
        let mut p_m = vec![0.0_f64; nm];
        let mut ap_m = vec![0.0_f64; nm];

        let eval_op = |grid: &[f64], out_m: &mut [f64], aw_buf: &mut [f64], ksym_tmp: &mut [f64]| {
            match method {
                FillMethod::Harmonic => {
                    self.apply_ksym(grid, out_m);
                }
                FillMethod::Screened { .. } => {
                    self.apply_ksym(grid, out_m);
                    for m_id in 0..nm {
                        out_m[m_id] += s_diag[m_id] * grid[self.missing_cells[m_id]];
                    }
                }
                FillMethod::Biharmonic => {
                    self.apply_bih(grid, aw_buf, out_m);
                }
                FillMethod::Blend {
                    alpha,
                    length_scale_rad,
                } => {
                    let w_h = 1.0 - alpha;
                    let w_b = alpha * length_scale_rad * length_scale_rad;
                    self.apply_ksym(grid, ksym_tmp);
                    self.apply_bih(grid, aw_buf, out_m);
                    for m_id in 0..nm {
                        out_m[m_id] = w_h * ksym_tmp[m_id] + w_b * out_m[m_id];
                    }
                }
            }
        };

        let compute_res = |work: &[f64],
                           r_m: &mut [f64],
                           aw_buf: &mut [f64],
                           ksym_tmp: &mut [f64]|
         -> f64 {
            eval_op(work, r_m, aw_buf, ksym_tmp);
            let mut abs_res = 0.0_f64;
            for m_id in 0..nm {
                let r = b_scr[m_id] - r_m[m_id];
                r_m[m_id] = r;
                let nr = (r / diag_m[m_id]).abs();
                if nr > abs_res {
                    abs_res = nr;
                }
            }
            abs_res
        };

        let use_ssor = matches!(
            method,
            FillMethod::Harmonic | FillMethod::Screened { .. }
        );
        let apply_precond = |r_m: &[f64], z_m: &mut [f64]| {
            if !use_ssor {
                for m_id in 0..nm {
                    z_m[m_id] = r_m[m_id] / diag_m[m_id];
                }
                return;
            }
            let om = 1.2_f64;
            for m_id in 0..nm {
                let mut lower = 0.0_f64;
                let s = self.ksym_row_ptr[m_id];
                let e = self.ksym_row_ptr[m_id + 1];
                for k in s..e {
                    let nbr_m = self.cell_to_missing[self.ksym_nbr_idx[k]];
                    if nbr_m < m_id {
                        lower += self.ksym_nbr_w[k] * z_m[nbr_m];
                    }
                }
                z_m[m_id] = om * (r_m[m_id] + lower) / diag_m[m_id];
            }
            for m_id in (0..nm).rev() {
                let mut upper = 0.0_f64;
                let s = self.ksym_row_ptr[m_id];
                let e = self.ksym_row_ptr[m_id + 1];
                for k in s..e {
                    let nbr_m = self.cell_to_missing[self.ksym_nbr_idx[k]];
                    if nbr_m < nm && nbr_m > m_id {
                        upper += self.ksym_nbr_w[k] * z_m[nbr_m];
                    }
                }
                z_m[m_id] += om * upper / diag_m[m_id];
            }
        };

        let tol_target = if tol.is_absolute {
            tol.atol
        } else {
            tol.rtol * scale
        };

        let mut abs_residual = compute_res(work, &mut r_m, &mut aw_buf, &mut ksym_tmp);
        if max_iter == 0 {
            return GridFillInfo {
                converged: abs_residual <= tol_target,
                n_iter: 0,
                rel_residual: abs_residual / scale,
                abs_residual,
                est_error: abs_residual,
                gap_radius: self.gap_radius,
                omega_used: 1.0,
                n_missing: nm,
            };
        }
        if abs_residual == 0.0 || abs_residual <= tol_target {
            return GridFillInfo {
                converged: true,
                n_iter: 1,
                rel_residual: abs_residual / scale,
                abs_residual,
                est_error: abs_residual,
                gap_radius: self.gap_radius,
                omega_used: 1.0,
                n_missing: nm,
            };
        }

        apply_precond(&r_m, &mut z_m);
        let mut rz = 0.0_f64;
        for m_id in 0..nm {
            let v = z_m[m_id];
            p_m[m_id] = v;
            p_grid[self.missing_cells[m_id]] = v;
            rz += r_m[m_id] * v;
        }

        let mut iter = 0_u32;
        let mut converged = false;
        let mut du_inf = abs_residual;

        while iter < max_iter {
            iter += 1;
            eval_op(&p_grid, &mut ap_m, &mut aw_buf, &mut ksym_tmp);

            let mut p_ap = 0.0_f64;
            for m_id in 0..nm {
                p_ap += p_m[m_id] * ap_m[m_id];
            }
            if !p_ap.is_finite() || p_ap <= 1e-300 * rz.abs().max(1.0) {
                abs_residual = compute_res(work, &mut r_m, &mut aw_buf, &mut ksym_tmp);
                converged = abs_residual <= tol_target;
                break;
            }

            let alpha_cg = rz / p_ap;
            let mut max_p = 0.0_f64;
            let mut max_nr = 0.0_f64;
            for m_id in 0..nm {
                let pm = p_m[m_id];
                work[self.missing_cells[m_id]] += alpha_cg * pm;
                r_m[m_id] -= alpha_cg * ap_m[m_id];
                let apm = pm.abs();
                if apm > max_p {
                    max_p = apm;
                }
                let nr = (r_m[m_id] / diag_m[m_id]).abs();
                if nr > max_nr {
                    max_nr = nr;
                }
            }
            du_inf = alpha_cg.abs() * max_p;
            abs_residual = max_nr;

            let refreshed = if iter % 50 == 0 || abs_residual <= tol_target {
                abs_residual = compute_res(work, &mut r_m, &mut aw_buf, &mut ksym_tmp);
                true
            } else {
                false
            };

            if refreshed && abs_residual <= tol_target {
                converged = true;
                break;
            }

            apply_precond(&r_m, &mut z_m);
            let mut rz_new = 0.0_f64;
            for m_id in 0..nm {
                rz_new += r_m[m_id] * z_m[m_id];
            }
            if !rz_new.is_finite() || rz_new <= 0.0 {
                if !refreshed {
                    abs_residual = compute_res(work, &mut r_m, &mut aw_buf, &mut ksym_tmp);
                }
                converged = abs_residual <= tol_target;
                break;
            }
            let beta = rz_new / rz;
            rz = rz_new;
            for m_id in 0..nm {
                let pv = z_m[m_id] + beta * p_m[m_id];
                p_m[m_id] = pv;
                p_grid[self.missing_cells[m_id]] = pv;
            }
        }

        if !converged {
            abs_residual = compute_res(work, &mut r_m, &mut aw_buf, &mut ksym_tmp);
            converged = abs_residual <= tol_target;
        }

        GridFillInfo {
            converged,
            n_iter: iter,
            rel_residual: abs_residual / scale,
            abs_residual,
            est_error: abs_residual.max(du_inf),
            gap_radius: self.gap_radius,
            omega_used: 1.0,
            n_missing: nm,
        }
    }
}

/// Legacy backward-compatible conservative spherical Poisson SOR on packed `(nt, sum(pl))` reduced Gaussian grids.
pub fn reduced_gaussian_poisson_fill_batch<T: GridFillFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    pl: &[usize],
    colat_rad: &[f64],
    opts: &SphericalOptions,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    let g_opts = opts.to_grid_fill_options();
    let infos = reduced_gaussian_fill_batch(grids, masks, nt, pl, colat_rad, &g_opts)?;
    let numiter = infos.iter().map(|i| i.n_iter).collect();
    let resmax = infos.iter().map(|i| i.abs_residual).collect();
    Ok((numiter, resmax))
}

fn build_reduced_mask_for_slice<T: GridFillFloat>(g_slice: &[T], npoints: usize) -> Vec<i32> {
    g_slice[..npoints]
        .iter()
        .map(|v| i32::from(!v.is_finite()))
        .collect()
}

/// Upgraded reduced Gaussian grid filling supporting `Harmonic`, `Screened`, `Biharmonic`,
/// `Blend`, dynamic BFS convergence, and automatic plan reuse across shared masks.
pub fn reduced_gaussian_fill_batch<T: GridFillFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    pl: &[usize],
    colat_rad: &[f64],
    opts: &GridFillOptions,
) -> Result<Vec<GridFillInfo>, String> {
    opts.method.validate()?;
    if let Some(om) = opts.omega {
        if !om.is_finite() || om <= 0.0 || om >= 2.0 {
            return Err(format!("relaxation parameter omega must lie in (0, 2), got {om}"));
        }
    }
    let nlat = pl.len();
    if nlat < 3 {
        return Err("Reduced Gaussian gridfill requires nlat >= 3".to_string());
    }
    let _ = compute_spherical_ring_metrics(colat_rad, pl)?;
    let npoints: usize = pl.iter().sum();
    if grids.len() < nt * npoints {
        return Err("grids buffer shorter than nt * sum(pl)".to_string());
    }
    if nt == 0 {
        return Ok(Vec::new());
    }

    if let Some(m) = masks {
        if m.len() == npoints {
            let plan = ReducedGridFillPlan::new(pl, colat_rad, m)?;
            return plan.fill_batch(grids, nt, opts);
        }
        if m.len() < nt * npoints {
            return Err("masks buffer shorter than nt * sum(pl)".to_string());
        }
        let first_m = &m[..npoints];
        let all_shared =
            nt == 1 || (1..nt).all(|k| &m[k * npoints..(k + 1) * npoints] == first_m);
        if all_shared {
            let plan = ReducedGridFillPlan::new(pl, colat_rad, first_m)?;
            return plan.fill_batch(grids, nt, opts);
        }

        let mut infos = vec![GridFillInfo::empty(); nt];
        if nt >= 2 && nt * npoints >= PAR_WORK_THRESHOLD {
            let results: Vec<Result<GridFillInfo, String>> = grids[..nt * npoints]
                .par_chunks_mut(npoints)
                .enumerate()
                .map(|(k, g_slice)| {
                    let plan = ReducedGridFillPlan::new(
                        pl,
                        colat_rad,
                        &m[k * npoints..(k + 1) * npoints],
                    )?;
                    plan.fill_slice(g_slice, opts)
                })
                .collect();
            for (dst, res) in infos.iter_mut().zip(results) {
                *dst = res?;
            }
        } else {
            for (k, (g_slice, dst)) in grids[..nt * npoints]
                .chunks_mut(npoints)
                .zip(infos.iter_mut())
                .enumerate()
            {
                let plan = ReducedGridFillPlan::new(
                    pl,
                    colat_rad,
                    &m[k * npoints..(k + 1) * npoints],
                )?;
                *dst = plan.fill_slice(g_slice, opts)?;
            }
        }
        return Ok(infos);
    }

    let first_m = build_reduced_mask_for_slice(&grids[..npoints], npoints);
    let mut all_shared = true;
    for k in 1..nt {
        let g_k = &grids[k * npoints..(k + 1) * npoints];
        for (idx, &v) in g_k.iter().enumerate() {
            if i32::from(!v.is_finite()) != first_m[idx] {
                all_shared = false;
                break;
            }
        }
        if !all_shared {
            break;
        }
    }
    if all_shared {
        let plan = ReducedGridFillPlan::new(pl, colat_rad, &first_m)?;
        return plan.fill_batch(grids, nt, opts);
    }

    let mut infos = vec![GridFillInfo::empty(); nt];
    if nt >= 2 && nt * npoints >= PAR_WORK_THRESHOLD {
        let results: Vec<Result<GridFillInfo, String>> = grids[..nt * npoints]
            .par_chunks_mut(npoints)
            .map(|g_slice| {
                let m_k = build_reduced_mask_for_slice(g_slice, npoints);
                let plan = ReducedGridFillPlan::new(pl, colat_rad, &m_k)?;
                plan.fill_slice(g_slice, opts)
            })
            .collect();
        for (dst, res) in infos.iter_mut().zip(results) {
            *dst = res?;
        }
    } else {
        for (g_slice, dst) in grids[..nt * npoints]
            .chunks_mut(npoints)
            .zip(infos.iter_mut())
        {
            let m_k = build_reduced_mask_for_slice(g_slice, npoints);
            let plan = ReducedGridFillPlan::new(pl, colat_rad, &m_k)?;
            *dst = plan.fill_slice(g_slice, opts)?;
        }
    }
    Ok(infos)
}

/// Upgraded 3D Cartesian vector wind `(u, v)` fill on packed reduced Gaussian grids `(nt, sum(pl))`.
#[allow(clippy::too_many_arguments)]
pub fn reduced_gaussian_fill_uv_batch<T: GridFillFloat>(
    u: &mut [T],
    v: &mut [T],
    masks_u: Option<&[i32]>,
    masks_v: Option<&[i32]>,
    nt: usize,
    pl: &[usize],
    colat_rad: &[f64],
    lon_rad: Option<&[f64]>,
    opts: &GridFillOptions,
) -> Result<Vec<GridFillInfo>, String> {
    opts.method.validate()?;
    let nlat = pl.len();
    if nlat < 3 {
        return Err("Reduced Gaussian gridfill requires nlat >= 3".to_string());
    }
    let _ = compute_spherical_ring_metrics(colat_rad, pl)?;
    let npoints: usize = pl.iter().sum();
    if let Some(lons) = lon_rad {
        if lons.len() != npoints {
            return Err(format!(
                "lon_rad length {} does not match sum(pl) {npoints}",
                lons.len()
            ));
        }
    }
    if u.len() < nt * npoints || v.len() < nt * npoints {
        return Err("u or v buffer shorter than nt * sum(pl)".to_string());
    }
    if nt == 0 {
        return Ok(Vec::new());
    }

    let validate_mask = |m_opt: Option<&[i32]>, name: &str| -> Result<(), String> {
        if let Some(m) = m_opt {
            if m.len() != npoints && m.len() < nt * npoints {
                return Err(format!("{name} buffer shorter than nt * sum(pl)"));
            }
        }
        Ok(())
    };
    validate_mask(masks_u, "masks_u")?;
    validate_mask(masks_v, "masks_v")?;

    let union_slice_mask = |u_k: &[T], v_k: &[T], k: usize| -> Vec<i32> {
        let mu_k = masks_u.map(|m| {
            if m.len() == npoints {
                m
            } else {
                &m[k * npoints..(k + 1) * npoints]
            }
        });
        let mv_k = masks_v.map(|m| {
            if m.len() == npoints {
                m
            } else {
                &m[k * npoints..(k + 1) * npoints]
            }
        });
        let mut out = vec![0_i32; npoints];
        for idx in 0..npoints {
            let bu = match mu_k {
                Some(m) => m[idx] != 0,
                None => !u_k[idx].is_finite(),
            };
            let bv = match mv_k {
                Some(m) => m[idx] != 0,
                None => !v_k[idx].is_finite(),
            };
            out[idx] = i32::from(bu || bv);
        }
        out
    };

    let first_m = union_slice_mask(&u[..npoints], &v[..npoints], 0);
    let mut all_shared = true;
    for k in 1..nt {
        if union_slice_mask(
            &u[k * npoints..(k + 1) * npoints],
            &v[k * npoints..(k + 1) * npoints],
            k,
        ) != first_m
        {
            all_shared = false;
            break;
        }
    }
    if all_shared {
        let plan = ReducedGridFillPlan::new(pl, colat_rad, &first_m)?;
        return plan.fill_uv_batch(u, v, lon_rad, nt, opts);
    }

    let mut infos = Vec::with_capacity(nt);
    for (k, (u_k, v_k)) in u[..nt * npoints]
        .chunks_mut(npoints)
        .zip(v[..nt * npoints].chunks_mut(npoints))
        .enumerate()
    {
        let m_k = union_slice_mask(u_k, v_k, k);
        let plan = ReducedGridFillPlan::new(pl, colat_rad, &m_k)?;
        let res = plan.fill_uv_batch(u_k, v_k, lon_rad, 1, opts)?;
        infos.push(res[0]);
    }
    Ok(infos)
}
