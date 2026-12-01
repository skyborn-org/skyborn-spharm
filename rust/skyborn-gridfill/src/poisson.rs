//! Planar 5-point Poisson SOR solver (compatible with `ajdawson/gridfill` and NCL
//! `poisson_grid_fill`), accelerated with span-compressed branchless sweeps,
//! hoisted schedules, zero-copy `f64` C-order paths, and a 4-wide `[f64; 4]`
//! shared-mask SIMD batch kernel.

use rayon::prelude::*;

use crate::{initialize_ring_values, GridFillFloat, InitMode, PAR_WORK_THRESHOLD};

/// Parameters controlling planar 5-point Poisson SOR relaxation.
#[derive(Clone, Copy, Debug)]
pub struct PoissonOptions {
    /// SOR relaxation factor (`relaxc`, typically `0.45..=0.6`).
    pub relaxc: f64,
    /// Absolute residual convergence tolerance on `|res|`.
    pub tolerance: f64,
    /// Maximum number of relaxation sweeps.
    pub itermax: u32,
    /// Whether longitude (`x`) wraps cyclically.
    pub cyclic: bool,
    /// Initial guess strategy for masked cells.
    pub init_mode: InitMode,
}

impl Default for PoissonOptions {
    fn default() -> Self {
        Self {
            relaxc: 0.6,
            tolerance: 1e-4,
            itermax: 500,
            cyclic: true,
            init_mode: InitMode::ZonalMean,
        }
    }
}

/// Precomputed per-row missing runs inside `1..nlon-1` plus explicit edge flags.
#[derive(Clone, Copy)]
struct RowSchedule {
    im1: usize,
    i: usize,
    ip1: usize,
    left_edge: bool,
    right_edge: bool,
    span_start: usize,
    span_end: usize,
}

/// Build the exact missing-cell sweep schedule and return total missing count.
fn build_row_schedules(
    mask: &[i32],
    nlat: usize,
    nlon: usize,
    rows: &mut Vec<RowSchedule>,
    spans: &mut Vec<(usize, usize)>,
) -> usize {
    rows.clear();
    spans.clear();
    let mut missing = 0usize;

    for i in 0..nlat {
        let im1 = if i == 0 { 1 } else { i - 1 };
        let ip1 = if i + 1 == nlat { nlat - 2 } else { i + 1 };
        let mrow = &mask[i * nlon..(i + 1) * nlon];

        let left_edge = mrow[0] != 0;
        let right_edge = mrow[nlon - 1] != 0;
        if left_edge {
            missing += 1;
        }
        if right_edge {
            missing += 1;
        }

        let span_start = spans.len();
        let mut j = 1usize;
        let last_inner = nlon - 1;
        while j < last_inner {
            if mrow[j] != 0 {
                let s = j;
                while j < last_inner && mrow[j] != 0 {
                    j += 1;
                }
                missing += j - s;
                spans.push((s, j));
            } else {
                j += 1;
            }
        }
        let span_end = spans.len();

        if left_edge || right_edge || span_start < span_end {
            rows.push(RowSchedule {
                im1,
                i,
                ip1,
                left_edge,
                right_edge,
                span_start,
                span_end,
            });
        }
    }

    missing
}

fn initialize_poisson_grid(
    grid: &mut [f64],
    mask: &[i32],
    nlat: usize,
    nlon: usize,
    opts: &PoissonOptions,
    constant_fallback: f64,
) {
    let mut seg_s = Vec::new();
    let mut seg_s_val = Vec::new();
    let mut seg_e = Vec::new();
    let mut seg_e_val = Vec::new();
    let row_fallback = match opts.init_mode {
        InitMode::ZonalMean => f64::NAN,
        InitMode::ZonalLinear | InitMode::Constant(_) => constant_fallback,
    };
    for i in 0..nlat {
        let g_row = &mut grid[i * nlon..(i + 1) * nlon];
        let m_row = &mask[i * nlon..(i + 1) * nlon];
        initialize_ring_values(
            g_row,
            m_row,
            opts.init_mode,
            opts.cyclic,
            row_fallback,
            &mut seg_s,
            &mut seg_s_val,
            &mut seg_e,
            &mut seg_e_val,
        );
    }
}

fn solve_with_schedule(
    grid: &mut [f64],
    mask: &[i32],
    nlat: usize,
    nlon: usize,
    opts: &PoissonOptions,
    constant_fallback: f64,
    rows: &[RowSchedule],
    spans: &[(usize, usize)],
    missing: usize,
) -> (u32, f64) {
    if missing == 0 {
        return (0, 0.0);
    }

    initialize_poisson_grid(grid, mask, nlat, nlon, opts, constant_fallback);

    let last = nlon - 1;
    let jm0 = if opts.cyclic { last } else { 1 };
    let jp_last = if opts.cyclic { 0 } else { nlon - 2 };
    let relaxc = opts.relaxc;
    let tolerance = opts.tolerance;
    let itermax = opts.itermax;

    let mut numiter: u32 = 0;
    let mut resmax: f64 = 0.0;
    let base = grid.as_mut_ptr();

    while numiter < itermax {
        resmax = 0.0;
        numiter += 1;

        for rs in rows {
            // SAFETY: `grid.len() >= nlat * nlon` is verified by callers, `im1/i/ip1 < nlat` by
            // `build_row_schedules`, `jm0 < nlon`, `jp_last < nlon`, and every span `(s, e)`
            // satisfies `1 <= s < e <= nlon - 1` so `j - 1 >= 0` and `j + 1 < nlon`.
            unsafe {
                let row_cur = base.add(rs.i * nlon);
                let row_up = base.add(rs.im1 * nlon);
                let row_dn = base.add(rs.ip1 * nlon);

                if rs.left_edge {
                    let cur = *row_cur;
                    let avg = 0.25 * (*row_up + *row_dn + *row_cur.add(jm0) + *row_cur.add(1));
                    let res = (avg - cur) * relaxc;
                    *row_cur = cur + res;
                    resmax = resmax.max(res.abs());
                }

                for &(s, e) in &spans[rs.span_start..rs.span_end] {
                    let mut left = *row_cur.add(s - 1);
                    for j in s..e {
                        let up = *row_up.add(j);
                        let dn = *row_dn.add(j);
                        let right = *row_cur.add(j + 1);
                        let cur = *row_cur.add(j);
                        let res = (0.25 * (up + dn + left + right) - cur) * relaxc;
                        let next = cur + res;
                        *row_cur.add(j) = next;
                        left = next;
                        resmax = resmax.max(res.abs());
                    }
                }

                if rs.right_edge {
                    let cur = *row_cur.add(last);
                    let avg = 0.25
                        * (*row_up.add(last)
                            + *row_dn.add(last)
                            + *row_cur.add(last - 1)
                            + *row_cur.add(jp_last));
                    let res = (avg - cur) * relaxc;
                    *row_cur.add(last) = cur + res;
                    resmax = resmax.max(res.abs());
                }
            }
        }

        if resmax <= tolerance {
            break;
        }
    }

    (numiter, resmax)
}

/// 4-wide `[f64; 4]` SIMD-friendly multi-RHS kernel executing the exact `(i, j)` sweep order
/// with per-lane active masks upon convergence so every slice obtains exact `(numiter, resmax)`
/// bit-for-bit identical to scalar `solve_with_schedule`.
fn solve_4wide_work_with_schedule(
    work4: &mut [[f64; 4]],
    _nlat: usize,
    nlon: usize,
    opts: &PoissonOptions,
    rows: &[RowSchedule],
    spans: &[(usize, usize)],
    missing: usize,
) -> ([u32; 4], [f64; 4]) {
    if missing == 0 {
        return ([0; 4], [0.0; 4]);
    }

    let last = nlon - 1;
    let jm0 = if opts.cyclic { last } else { 1 };
    let jp_last = if opts.cyclic { 0 } else { nlon - 2 };
    let relaxc = opts.relaxc;
    let tolerance = opts.tolerance;
    let itermax = opts.itermax;

    let mut active = [true; 4];
    let mut numiter = [0_u32; 4];
    let mut resmax = [0.0_f64; 4];
    let base = work4.as_mut_ptr();

    for _ in 0..itermax {
        let mut lane_resmax = [0.0_f64; 4];

        for rs in rows {
            // SAFETY: `work4.len() >= nlat * nlon`, `im1/i/ip1 < nlat`, `jm0 < nlon`,
            // `jp_last < nlon`, and `1 <= s < e <= nlon - 1`.
            unsafe {
                let row_cur = base.add(rs.i * nlon);
                let row_up = base.add(rs.im1 * nlon);
                let row_dn = base.add(rs.ip1 * nlon);

                if rs.left_edge {
                    let cur = *row_cur;
                    let up = *row_up;
                    let dn = *row_dn;
                    let wm = *row_cur.add(jm0);
                    let ep = *row_cur.add(1);
                    let mut next = cur;
                    for lane in 0..4 {
                        let res =
                            (0.25 * (up[lane] + dn[lane] + wm[lane] + ep[lane]) - cur[lane])
                                * relaxc;
                        if active[lane] {
                            next[lane] = cur[lane] + res;
                            lane_resmax[lane] = lane_resmax[lane].max(res.abs());
                        }
                    }
                    *row_cur = next;
                }

                for &(s, e) in &spans[rs.span_start..rs.span_end] {
                    let mut left = *row_cur.add(s - 1);
                    for j in s..e {
                        let up = *row_up.add(j);
                        let dn = *row_dn.add(j);
                        let right = *row_cur.add(j + 1);
                        let cur = *row_cur.add(j);
                        let mut next = cur;
                        for lane in 0..4 {
                            let res =
                                (0.25 * (up[lane] + dn[lane] + left[lane] + right[lane])
                                    - cur[lane])
                                    * relaxc;
                            if active[lane] {
                                next[lane] = cur[lane] + res;
                                lane_resmax[lane] = lane_resmax[lane].max(res.abs());
                            }
                        }
                        *row_cur.add(j) = next;
                        left = next;
                    }
                }

                if rs.right_edge {
                    let cur = *row_cur.add(last);
                    let up = *row_up.add(last);
                    let dn = *row_dn.add(last);
                    let wm = *row_cur.add(last - 1);
                    let ep = *row_cur.add(jp_last);
                    let mut next = cur;
                    for lane in 0..4 {
                        let res =
                            (0.25 * (up[lane] + dn[lane] + wm[lane] + ep[lane]) - cur[lane])
                                * relaxc;
                        if active[lane] {
                            next[lane] = cur[lane] + res;
                            lane_resmax[lane] = lane_resmax[lane].max(res.abs());
                        }
                    }
                    *row_cur.add(last) = next;
                }
            }
        }

        for lane in 0..4 {
            if active[lane] {
                numiter[lane] += 1;
                resmax[lane] = lane_resmax[lane];
                if lane_resmax[lane] <= tolerance {
                    active[lane] = false;
                }
            }
        }
        if !active[0] && !active[1] && !active[2] && !active[3] {
            break;
        }
    }

    (numiter, resmax)
}

/// Run planar 5-point Poisson SOR in-place on one contiguous `(nlat, nlon)` `f64` grid and matching mask.
///
/// Visits missing cells in the exact `(i, j)` lexicographical sweep order of `ajdawson/gridfill`'s
/// `_gridfill.pyx` and applies identical boundary & initialization semantics.
pub fn poisson_fill_slice_inplace(
    grid: &mut [f64],
    mask: &[i32],
    nlat: usize,
    nlon: usize,
    opts: &PoissonOptions,
) -> Result<(u32, f64), String> {
    let fallback = match opts.init_mode {
        InitMode::Constant(v) => v,
        InitMode::ZonalMean | InitMode::ZonalLinear => 0.0,
    };
    poisson_fill_slice_inplace_with_const(grid, mask, nlat, nlon, opts, fallback)
}

/// Exact planar 5-point Poisson SOR variant preserving explicit `constant_fallback` for all-missing rows
/// under `InitMode::ZonalLinear`.
pub fn poisson_fill_slice_inplace_with_const(
    grid: &mut [f64],
    mask: &[i32],
    nlat: usize,
    nlon: usize,
    opts: &PoissonOptions,
    constant_fallback: f64,
) -> Result<(u32, f64), String> {
    if nlat < 3 || nlon < 3 {
        return Err(format!(
            "The x and y directions must have at least 3 points, got x: {nlon} and y: {nlat}"
        ));
    }
    let plane = nlat * nlon;
    if grid.len() < plane || mask.len() < plane {
        return Err("grid or mask buffer shorter than nlat * nlon".to_string());
    }
    let mut rows = Vec::with_capacity(nlat);
    let mut spans = Vec::new();
    let missing = build_row_schedules(mask, nlat, nlon, &mut rows, &mut spans);
    Ok(solve_with_schedule(
        grid,
        mask,
        nlat,
        nlon,
        opts,
        constant_fallback,
        &rows,
        &spans,
        missing,
    ))
}

/// Fill a 3D `(nlat, nlon, ngrid)` gridfill batch given arbitrary array strides (in element units),
/// matching `skybornbackend.gridfill._gridfill.poisson_fill_grids` bit-for-bit in `numiter`,
/// `resmax`, and filled values.
pub fn poisson_fill_grids_strided(
    grids: &mut [f64],
    g_strides: [isize; 3],
    masks: &[i32],
    m_strides: [isize; 3],
    shape: [usize; 3],
    opts: &PoissonOptions,
    constant_fallback: f64,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    let [nlat, nlon, ngrid] = shape;
    if nlat < 3 || nlon < 3 {
        return Err(format!(
            "The x and y directions must have at least 3 points, got x: {nlon} and y: {nlat}"
        ));
    }
    if ngrid == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let plane = nlat * nlon;

    // Fast zero-copy single-grid C-order path.
    if ngrid == 1
        && g_strides[1] == g_strides[2].abs().max(1)
        && g_strides[0] == (nlon as isize) * g_strides[1]
        && m_strides[0] == (nlon as isize) * m_strides[1]
        && g_strides[1] == 1
        && m_strides[1] == 1
        && grids.len() >= plane
        && masks.len() >= plane
    {
        let (it, res) = poisson_fill_slice_inplace_with_const(
            &mut grids[..plane],
            &masks[..plane],
            nlat,
            nlon,
            opts,
            constant_fallback,
        )?;
        return Ok((vec![it], vec![res]));
    }

    // Pack masks into `(ngrid, plane)` planes and check if mask is shared across all slices.
    let mut shared_mask = m_strides[2] == 0;
    let mut first_mask = vec![0_i32; plane];
    for i in 0..nlat {
        let mi = (i as isize) * m_strides[0];
        for j in 0..nlon {
            first_mask[i * nlon + j] = masks[(mi + (j as isize) * m_strides[1]) as usize];
        }
    }

    let mut packed_masks: Option<Vec<i32>> = None;
    if !shared_mask && ngrid > 1 {
        let mut all_equal = true;
        let mut pm = vec![0_i32; ngrid * plane];
        pm[..plane].copy_from_slice(&first_mask);
        for k in 1..ngrid {
            let m_base = (k as isize) * m_strides[2];
            let dst_m = &mut pm[k * plane..(k + 1) * plane];
            for i in 0..nlat {
                let mi = m_base + (i as isize) * m_strides[0];
                for j in 0..nlon {
                    dst_m[i * nlon + j] = masks[(mi + (j as isize) * m_strides[1]) as usize];
                }
            }
            if all_equal && dst_m != first_mask.as_slice() {
                all_equal = false;
            }
        }
        if all_equal {
            shared_mask = true;
        } else {
            packed_masks = Some(pm);
        }
    }

    // Pack grids into `(ngrid, plane)` planes.
    let mut packed_grids = vec![0.0_f64; ngrid * plane];
    for k in 0..ngrid {
        let g_base = (k as isize) * g_strides[2];
        let dst_g = &mut packed_grids[k * plane..(k + 1) * plane];
        for i in 0..nlat {
            let gi = g_base + (i as isize) * g_strides[0];
            for j in 0..nlon {
                let g_idx = (gi + (j as isize) * g_strides[1]) as usize;
                dst_g[i * nlon + j] = grids[g_idx];
            }
        }
    }

    let mut numiter = vec![0_u32; ngrid];
    let mut resmax = vec![0.0_f64; ngrid];
    let par = ngrid >= 2 && ngrid * plane >= PAR_WORK_THRESHOLD;

    if shared_mask {
        let mut rows = Vec::with_capacity(nlat);
        let mut spans = Vec::new();
        let missing = build_row_schedules(&first_mask, nlat, nlon, &mut rows, &mut spans);
        if missing == 0 {
            return Ok((numiter, resmax));
        }

        let n_quads = ngrid / 4;
        let rem_start = n_quads * 4;

        if n_quads > 0 {
            let (quad_grids, rem_grids) = packed_grids.split_at_mut(rem_start * plane);
            let (quad_ni, rem_ni) = numiter.split_at_mut(rem_start);
            let (quad_rm, rem_rm) = resmax.split_at_mut(rem_start);

            let run_quad = |chunk_g: &mut [f64], ni4: &mut [u32], rm4: &mut [f64]| {
                for lane in 0..4 {
                    let g_lane = &mut chunk_g[lane * plane..(lane + 1) * plane];
                    initialize_poisson_grid(
                        g_lane,
                        &first_mask,
                        nlat,
                        nlon,
                        opts,
                        constant_fallback,
                    );
                }
                let mut work4 = vec![[0.0_f64; 4]; plane];
                let (s0, rest) = chunk_g.split_at(plane);
                let (s1, rest) = rest.split_at(plane);
                let (s2, s3) = rest.split_at(plane);
                for idx in 0..plane {
                    work4[idx] = [s0[idx], s1[idx], s2[idx], s3[idx]];
                }
                let (ni, rm) = solve_4wide_work_with_schedule(
                    &mut work4,
                    nlat,
                    nlon,
                    opts,
                    &rows,
                    &spans,
                    missing,
                );
                let (s0, rest) = chunk_g.split_at_mut(plane);
                let (s1, rest) = rest.split_at_mut(plane);
                let (s2, s3) = rest.split_at_mut(plane);
                for (idx, &m) in first_mask.iter().enumerate() {
                    if m != 0 {
                        let v = work4[idx];
                        s0[idx] = v[0];
                        s1[idx] = v[1];
                        s2[idx] = v[2];
                        s3[idx] = v[3];
                    }
                }
                ni4.copy_from_slice(&ni);
                rm4.copy_from_slice(&rm);
            };

            if par && n_quads >= 2 {
                quad_grids
                    .par_chunks_mut(4 * plane)
                    .zip(quad_ni.par_chunks_mut(4))
                    .zip(quad_rm.par_chunks_mut(4))
                    .for_each(|((cg, ni4), rm4)| run_quad(cg, ni4, rm4));
            } else {
                for ((cg, ni4), rm4) in quad_grids
                    .chunks_mut(4 * plane)
                    .zip(quad_ni.chunks_mut(4))
                    .zip(quad_rm.chunks_mut(4))
                {
                    run_quad(cg, ni4, rm4);
                }
            }

            if !rem_grids.is_empty() {
                for ((g, ni), rm) in rem_grids
                    .chunks_mut(plane)
                    .zip(rem_ni.iter_mut())
                    .zip(rem_rm.iter_mut())
                {
                    let (it, rs) = solve_with_schedule(
                        g,
                        &first_mask,
                        nlat,
                        nlon,
                        opts,
                        constant_fallback,
                        &rows,
                        &spans,
                        missing,
                    );
                    *ni = it;
                    *rm = rs;
                }
            }
        } else if par {
            packed_grids
                .par_chunks_mut(plane)
                .zip(numiter.par_iter_mut())
                .zip(resmax.par_iter_mut())
                .for_each(|((g, ni), rm)| {
                    let (it, rs) = solve_with_schedule(
                        g,
                        &first_mask,
                        nlat,
                        nlon,
                        opts,
                        constant_fallback,
                        &rows,
                        &spans,
                        missing,
                    );
                    *ni = it;
                    *rm = rs;
                });
        } else {
            for ((g, ni), rm) in packed_grids
                .chunks_mut(plane)
                .zip(numiter.iter_mut())
                .zip(resmax.iter_mut())
            {
                let (it, rs) = solve_with_schedule(
                    g,
                    &first_mask,
                    nlat,
                    nlon,
                    opts,
                    constant_fallback,
                    &rows,
                    &spans,
                    missing,
                );
                *ni = it;
                *rm = rs;
            }
        }

        // Scatter solved values back using `first_mask`.
        for k in 0..ngrid {
            let g_base = (k as isize) * g_strides[2];
            let src_g = &packed_grids[k * plane..(k + 1) * plane];
            for i in 0..nlat {
                let gi = g_base + (i as isize) * g_strides[0];
                for j in 0..nlon {
                    let idx = i * nlon + j;
                    if first_mask[idx] != 0 {
                        let g_idx = (gi + (j as isize) * g_strides[1]) as usize;
                        grids[g_idx] = src_g[idx];
                    }
                }
            }
        }
        return Ok((numiter, resmax));
    }

    let pm = packed_masks.as_deref().unwrap_or(&first_mask);
    if par {
        packed_grids
            .par_chunks_mut(plane)
            .zip(pm.par_chunks(plane))
            .zip(numiter.par_iter_mut())
            .zip(resmax.par_iter_mut())
            .for_each(|(((g, m), ni), rm)| {
                let (it, rs) = poisson_fill_slice_inplace_with_const(
                    g,
                    m,
                    nlat,
                    nlon,
                    opts,
                    constant_fallback,
                )
                .expect("validated shape");
                *ni = it;
                *rm = rs;
            });
    } else {
        for k in 0..ngrid {
            let g = &mut packed_grids[k * plane..(k + 1) * plane];
            let m = &pm[k * plane..(k + 1) * plane];
            let (it, rs) = poisson_fill_slice_inplace_with_const(
                g,
                m,
                nlat,
                nlon,
                opts,
                constant_fallback,
            )?;
            numiter[k] = it;
            resmax[k] = rs;
        }
    }

    for k in 0..ngrid {
        let g_base = (k as isize) * g_strides[2];
        let src_g = &packed_grids[k * plane..(k + 1) * plane];
        let src_m = &pm[k * plane..(k + 1) * plane];
        for i in 0..nlat {
            let gi = g_base + (i as isize) * g_strides[0];
            for j in 0..nlon {
                let idx = i * nlon + j;
                if src_m[idx] != 0 {
                    let g_idx = (gi + (j as isize) * g_strides[1]) as usize;
                    grids[g_idx] = src_g[idx];
                }
            }
        }
    }

    Ok((numiter, resmax))
}

fn solve_shared_mask_corder<T: GridFillFloat>(
    grids: &mut [T],
    mask: &[i32],
    nt: usize,
    nlat: usize,
    nlon: usize,
    opts: &PoissonOptions,
) -> (Vec<u32>, Vec<f64>) {
    let plane = nlat * nlon;
    let mut numiter = vec![0_u32; nt];
    let mut resmax = vec![0.0_f64; nt];

    let mut rows = Vec::with_capacity(nlat);
    let mut spans = Vec::new();
    let missing = build_row_schedules(mask, nlat, nlon, &mut rows, &mut spans);
    if missing == 0 {
        return (numiter, resmax);
    }

    let fallback = match opts.init_mode {
        InitMode::Constant(v) => v,
        InitMode::ZonalMean | InitMode::ZonalLinear => 0.0,
    };

    let n_quads = nt / 4;
    let rem_start = n_quads * 4;
    let par = nt >= 2 && nt * plane >= PAR_WORK_THRESHOLD;

    if n_quads > 0 {
        let (quad_g, rem_g) = grids[..nt * plane].split_at_mut(rem_start * plane);
        let (quad_ni, rem_ni) = numiter.split_at_mut(rem_start);
        let (quad_rm, rem_rm) = resmax.split_at_mut(rem_start);

        let run_quad = |chunk_g: &mut [T], ni4: &mut [u32], rm4: &mut [f64]| {
            let mut tmp = vec![0.0_f64; 4 * plane];
            for lane in 0..4 {
                let src = &chunk_g[lane * plane..(lane + 1) * plane];
                let dst = &mut tmp[lane * plane..(lane + 1) * plane];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = s.to_f64();
                }
                initialize_poisson_grid(dst, mask, nlat, nlon, opts, fallback);
            }
            let mut work4 = vec![[0.0_f64; 4]; plane];
            let (s0, rest) = tmp.split_at(plane);
            let (s1, rest) = rest.split_at(plane);
            let (s2, s3) = rest.split_at(plane);
            for idx in 0..plane {
                work4[idx] = [s0[idx], s1[idx], s2[idx], s3[idx]];
            }
            let (ni, rm) =
                solve_4wide_work_with_schedule(&mut work4, nlat, nlon, opts, &rows, &spans, missing);
            let (d0, rest) = chunk_g.split_at_mut(plane);
            let (d1, rest) = rest.split_at_mut(plane);
            let (d2, d3) = rest.split_at_mut(plane);
            for (idx, &m) in mask.iter().enumerate() {
                if m != 0 {
                    let v = work4[idx];
                    d0[idx] = T::from_f64(v[0]);
                    d1[idx] = T::from_f64(v[1]);
                    d2[idx] = T::from_f64(v[2]);
                    d3[idx] = T::from_f64(v[3]);
                }
            }
            ni4.copy_from_slice(&ni);
            rm4.copy_from_slice(&rm);
        };

        if par && n_quads >= 2 {
            quad_g
                .par_chunks_mut(4 * plane)
                .zip(quad_ni.par_chunks_mut(4))
                .zip(quad_rm.par_chunks_mut(4))
                .for_each(|((cg, ni4), rm4)| run_quad(cg, ni4, rm4));
        } else {
            for ((cg, ni4), rm4) in quad_g
                .chunks_mut(4 * plane)
                .zip(quad_ni.chunks_mut(4))
                .zip(quad_rm.chunks_mut(4))
            {
                run_quad(cg, ni4, rm4);
            }
        }

        for ((g_slice, ni), rm) in rem_g
            .chunks_mut(plane)
            .zip(rem_ni.iter_mut())
            .zip(rem_rm.iter_mut())
        {
            if let Some(g64) = T::as_f64_slice_mut(g_slice) {
                let (it, rs) = solve_with_schedule(
                    g64,
                    mask,
                    nlat,
                    nlon,
                    opts,
                    fallback,
                    &rows,
                    &spans,
                    missing,
                );
                *ni = it;
                *rm = rs;
            } else {
                let mut work: Vec<f64> = g_slice.iter().map(|v| v.to_f64()).collect();
                let (it, rs) = solve_with_schedule(
                    &mut work,
                    mask,
                    nlat,
                    nlon,
                    opts,
                    fallback,
                    &rows,
                    &spans,
                    missing,
                );
                *ni = it;
                *rm = rs;
                for (dst, (&w, &m)) in g_slice.iter_mut().zip(work.iter().zip(mask.iter())) {
                    if m != 0 {
                        *dst = T::from_f64(w);
                    }
                }
            }
        }
        return (numiter, resmax);
    }

    let solve_rem = |g_slice: &mut [T], ni: &mut u32, rm: &mut f64| {
        if let Some(g64) = T::as_f64_slice_mut(g_slice) {
            let (it, rs) = solve_with_schedule(
                g64,
                mask,
                nlat,
                nlon,
                opts,
                fallback,
                &rows,
                &spans,
                missing,
            );
            *ni = it;
            *rm = rs;
        } else {
            let mut work: Vec<f64> = g_slice.iter().map(|v| v.to_f64()).collect();
            let (it, rs) = solve_with_schedule(
                &mut work,
                mask,
                nlat,
                nlon,
                opts,
                fallback,
                &rows,
                &spans,
                missing,
            );
            *ni = it;
            *rm = rs;
            for (dst, (&w, &m)) in g_slice.iter_mut().zip(work.iter().zip(mask.iter())) {
                if m != 0 {
                    *dst = T::from_f64(w);
                }
            }
        }
    };

    if par {
        grids[..nt * plane]
            .par_chunks_mut(plane)
            .zip(numiter.par_iter_mut())
            .zip(resmax.par_iter_mut())
            .for_each(|((g, ni), rm)| solve_rem(g, ni, rm));
    } else {
        for ((g, ni), rm) in grids[..nt * plane]
            .chunks_mut(plane)
            .zip(numiter.iter_mut())
            .zip(resmax.iter_mut())
        {
            solve_rem(g, ni, rm);
        }
    }

    (numiter, resmax)
}

/// Zero-copy C-order `(nt, nlat, nlon)` planar Poisson SOR batch fill with a single 2D shared mask `(nlat, nlon)`.
///
/// Hoists `RowSchedule` once across all `nt` slices and dispatches 4-wide `[f64; 4]` SIMD sweeps.
pub fn poisson_fill_corder_shared_mask<T: GridFillFloat>(
    grids: &mut [T],
    mask: &[i32],
    nt: usize,
    nlat: usize,
    nlon: usize,
    opts: &PoissonOptions,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    if nlat < 3 || nlon < 3 {
        return Err(format!(
            "The x and y directions must have at least 3 points, got x: {nlon} and y: {nlat}"
        ));
    }
    let plane = nlat * nlon;
    if grids.len() < nt * plane {
        return Err("grids buffer shorter than nt * nlat * nlon".to_string());
    }
    if mask.len() < plane {
        return Err("mask buffer shorter than nlat * nlon".to_string());
    }
    if nt == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    Ok(solve_shared_mask_corder(
        grids,
        &mask[..plane],
        nt,
        nlat,
        nlon,
        opts,
    ))
}

/// Zero-copy C-order `(nt, nlat, nlon)` planar Poisson SOR batch fill supporting `f32` and `f64`.
///
/// If `masks` is `None`, non-finite values (`!v.is_finite()`) are treated as missing.
/// When `masks` is `Some` and all `nt` slices share the same mask (or a single `(nlat, nlon)`
/// mask is passed when `nt > 1`), automatically hoists `RowSchedule` and uses the 4-wide kernel.
/// For `f64` with `masks = Some(...)`, solves directly in-place with zero intermediate grid copies.
pub fn poisson_fill_corder<T: GridFillFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    nlat: usize,
    nlon: usize,
    opts: &PoissonOptions,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    if nlat < 3 || nlon < 3 {
        return Err(format!(
            "The x and y directions must have at least 3 points, got x: {nlon} and y: {nlat}"
        ));
    }
    let plane = nlat * nlon;
    if grids.len() < nt * plane {
        return Err("grids buffer shorter than nt * nlat * nlon".to_string());
    }
    if nt == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if let Some(m) = masks {
        if m.len() == plane && nt > 1 {
            return Ok(solve_shared_mask_corder(grids, m, nt, nlat, nlon, opts));
        }
        if m.len() < nt * plane {
            return Err("masks buffer shorter than nt * nlat * nlon".to_string());
        }
        let first_m = &m[..plane];
        let all_shared = nt == 1 || (1..nt).all(|k| &m[k * plane..(k + 1) * plane] == first_m);
        if all_shared {
            return Ok(solve_shared_mask_corder(
                grids,
                first_m,
                nt,
                nlat,
                nlon,
                opts,
            ));
        }
    }

    let mut numiter = vec![0_u32; nt];
    let mut resmax = vec![0.0_f64; nt];

    let solve_one = |(k, g_slice, ni, rm): (usize, &mut [T], &mut u32, &mut f64)| {
        if let Some(m_all) = masks {
            let m_slice = &m_all[k * plane..(k + 1) * plane];
            if let Some(g64) = T::as_f64_slice_mut(g_slice) {
                let (it, rs) = poisson_fill_slice_inplace(g64, m_slice, nlat, nlon, opts)
                    .expect("validated dims");
                *ni = it;
                *rm = rs;
            } else {
                let mut work: Vec<f64> = g_slice.iter().map(|v| v.to_f64()).collect();
                let (it, rs) = poisson_fill_slice_inplace(&mut work, m_slice, nlat, nlon, opts)
                    .expect("validated dims");
                *ni = it;
                *rm = rs;
                for (dst, (&w, &m)) in g_slice.iter_mut().zip(work.iter().zip(m_slice.iter())) {
                    if m != 0 {
                        *dst = T::from_f64(w);
                    }
                }
            }
            return;
        }

        // `masks == None`: derive mask from `!v.is_finite()`, prefill with global valid mean.
        let mut derived_mask = vec![0_i32; plane];
        if let Some(g64) = T::as_f64_slice_mut(g_slice) {
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for (&v, dm) in g64.iter().zip(derived_mask.iter_mut()) {
                if v.is_finite() {
                    sum += v;
                    count += 1;
                } else {
                    *dm = 1;
                }
            }
            let global_mean = if count > 0 { sum / (count as f64) } else { 0.0 };
            for (dst, &dm) in g64.iter_mut().zip(derived_mask.iter()) {
                if dm != 0 {
                    *dst = global_mean;
                }
            }
            let (it, rs) = poisson_fill_slice_inplace(g64, &derived_mask, nlat, nlon, opts)
                .expect("validated dims");
            *ni = it;
            *rm = rs;
        } else {
            let mut work = vec![0.0_f64; plane];
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for ((dst, dm), &src) in work
                .iter_mut()
                .zip(derived_mask.iter_mut())
                .zip(g_slice.iter())
            {
                let v = src.to_f64();
                *dst = v;
                if v.is_finite() {
                    sum += v;
                    count += 1;
                } else {
                    *dm = 1;
                }
            }
            let global_mean = if count > 0 { sum / (count as f64) } else { 0.0 };
            for (dst, &dm) in work.iter_mut().zip(derived_mask.iter()) {
                if dm != 0 {
                    *dst = global_mean;
                }
            }
            let (it, rs) = poisson_fill_slice_inplace(&mut work, &derived_mask, nlat, nlon, opts)
                .expect("validated dims");
            *ni = it;
            *rm = rs;
            for (dst, (&w, &m)) in g_slice.iter_mut().zip(work.iter().zip(derived_mask.iter())) {
                if m != 0 {
                    *dst = T::from_f64(w);
                }
            }
        }
    };

    if nt >= 2 && nt * plane >= PAR_WORK_THRESHOLD {
        grids[..nt * plane]
            .par_chunks_mut(plane)
            .enumerate()
            .zip(numiter.par_iter_mut())
            .zip(resmax.par_iter_mut())
            .for_each(|(((k, g), ni), rm)| solve_one((k, g, ni, rm)));
    } else {
        for ((k, g), (ni, rm)) in grids[..nt * plane]
            .chunks_mut(plane)
            .enumerate()
            .zip(numiter.iter_mut().zip(resmax.iter_mut()))
        {
            solve_one((k, g, ni, rm));
        }
    }

    Ok((numiter, resmax))
}
