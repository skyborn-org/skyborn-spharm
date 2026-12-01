//! PyO3 bindings for `skyborn-gridfill` exposed as `skybornspharm._spharm_rs.gridfill`.
//!
//! Exposes:
//! - `fill_regular`: spherical-metric PDE fill (`harmonic`, `biharmonic`, `blend`, `screened`) on regular/Gaussian `(..., nlat, nlon)` grids;
//! - `fill_regular_uv`: 3D Cartesian `(Vx, Vy, Vz)` tangent-projected vector wind fill on regular/Gaussian grids;
//! - `fill_reduced`: spherical-metric PDE fill on packed reduced Gaussian `(..., sum(pl))` grids;
//! - `fill_reduced_uv`: 3D Cartesian tangent-projected vector wind fill on packed reduced Gaussian grids;
//! - `fill_poisson`: planar 5-point Poisson SOR fill (compatible with `ajdawson/gridfill`) on `(..., nlat, nlon)` grids;
//! - `SphericalPlan` and `ReducedPlan`: reusable fixed-mask solver plans with `.fill(...)` and `.fill_uv(...)`.

use std::borrow::Cow;

use numpy::{
    Element, PyReadonlyArray1, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use skyborn_gridfill::poisson::{
    poisson_fill_corder, poisson_fill_slice_inplace_with_const, PoissonOptions,
};
use skyborn_gridfill::reduced::{
    reduced_gaussian_fill_batch, reduced_gaussian_fill_uv_batch, ReducedGridFillPlan,
};
use skyborn_gridfill::spherical::{
    spherical_fill_batch, spherical_fill_uv_batch, SphericalGridFillPlan,
};
use skyborn_gridfill::{
    compute_gap_radius_2d, FillMethod, GridFillFloat, GridFillInfo, GridFillOptions, InitMode,
    MaxIterSpec, ToleranceSpec, PAR_WORK_THRESHOLD,
};

use crate::maybe_detach;

const DEFAULT_SCREENED_LENGTH_RAD: f64 = 2_000_000.0 / 6_371_200.0;

#[derive(Clone, Copy)]
struct ParsedInit {
    mode: InitMode,
    global_mean: bool,
}

fn parse_init_mode(init_mode: &str, initial_value: f64) -> PyResult<ParsedInit> {
    if !initial_value.is_finite() {
        return Err(PyValueError::new_err(format!(
            "initial_value must be finite, got {initial_value}"
        )));
    }
    match init_mode {
        "zonal_mean" | "zonal" => Ok(ParsedInit {
            mode: InitMode::ZonalMean,
            global_mean: false,
        }),
        "zonal_linear" => Ok(ParsedInit {
            mode: InitMode::ZonalLinear,
            global_mean: false,
        }),
        "constant" | "value" => Ok(ParsedInit {
            mode: InitMode::Constant(initial_value),
            global_mean: false,
        }),
        "zero" => Ok(ParsedInit {
            mode: InitMode::Constant(0.0),
            global_mean: false,
        }),
        "global_mean" => Ok(ParsedInit {
            mode: InitMode::ZonalMean,
            global_mean: true,
        }),
        other => Err(PyValueError::new_err(format!(
            "unknown init_mode '{other}', expected 'zonal_mean', 'global_mean', 'zonal_linear', 'constant', 'value', or 'zero'"
        ))),
    }
}

fn parse_method(
    method: &str,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
) -> PyResult<FillMethod> {
    let m = match method {
        "harmonic" | "laplace" => FillMethod::Harmonic,
        "biharmonic" => FillMethod::Biharmonic,
        "blend" => FillMethod::Blend {
            alpha: blend_alpha,
            length_scale_rad: blend_length_rad,
        },
        "screened" | "helmholtz" => FillMethod::Screened {
            length_scale_rad: length_scale_rad.unwrap_or(DEFAULT_SCREENED_LENGTH_RAD),
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown method '{other}', expected 'harmonic', 'biharmonic', 'blend', or 'screened'"
            )))
        }
    };
    m.validate().map_err(PyValueError::new_err)?;
    Ok(m)
}

fn parse_tol(
    rtol: Option<&Bound<'_, PyAny>>,
    atol: Option<f64>,
) -> PyResult<ToleranceSpec> {
    let rtol_provided = rtol.is_some_and(|obj| !obj.is_none());
    if rtol_provided && atol.is_some() {
        return Err(PyValueError::new_err(
            "specify either rtol or atol, not both",
        ));
    }
    if let Some(a) = atol {
        if !a.is_finite() || a < 0.0 {
            return Err(PyValueError::new_err(format!(
                "atol must be finite and >= 0, got {a}"
            )));
        }
        return Ok(ToleranceSpec::Absolute(a));
    }
    if let Some(obj) = rtol {
        if !obj.is_none() {
            if let Ok(s) = obj.extract::<String>() {
                if s.eq_ignore_ascii_case("auto") {
                    return Ok(ToleranceSpec::Auto);
                }
                return Err(PyValueError::new_err(format!(
                    "unknown rtol string '{s}', expected 'auto' or positive float"
                )));
            }
            if let Ok(v) = obj.extract::<f64>() {
                if !v.is_finite() || v <= 0.0 {
                    return Err(PyValueError::new_err(format!(
                        "rtol must be finite and > 0, got {v}"
                    )));
                }
                return Ok(ToleranceSpec::Relative(v));
            }
            return Err(PyValueError::new_err(
                "rtol must be 'auto', a positive float, or None",
            ));
        }
    }
    Ok(ToleranceSpec::Auto)
}

fn parse_max_iter(max_iter: Option<&Bound<'_, PyAny>>) -> PyResult<MaxIterSpec> {
    if let Some(obj) = max_iter {
        if !obj.is_none() {
            if let Ok(s) = obj.extract::<String>() {
                if s.eq_ignore_ascii_case("auto") {
                    return Ok(MaxIterSpec::Auto);
                }
                return Err(PyValueError::new_err(format!(
                    "unknown max_iter string '{s}', expected 'auto' or non-negative int"
                )));
            }
            if let Ok(n) = obj.extract::<u32>() {
                return Ok(MaxIterSpec::Fixed(n));
            }
            return Err(PyValueError::new_err(
                "max_iter must be 'auto', a non-negative integer, or None",
            ));
        }
    }
    Ok(MaxIterSpec::Auto)
}

fn validate_omega(omega: Option<f64>) -> PyResult<Option<f64>> {
    if let Some(om) = omega {
        if !om.is_finite() || om <= 0.0 || om >= 2.0 {
            return Err(PyValueError::new_err(format!(
                "relaxation parameter omega must lie in (0, 2), got {om}"
            )));
        }
    }
    Ok(omega)
}

#[allow(clippy::too_many_arguments)]
fn build_options(
    method: &str,
    init_mode: &str,
    initial_value: f64,
    rtol: Option<&Bound<'_, PyAny>>,
    atol: Option<f64>,
    max_iter: Option<&Bound<'_, PyAny>>,
    omega: Option<f64>,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
) -> PyResult<(GridFillOptions, bool)> {
    let parsed_init = parse_init_mode(init_mode, initial_value)?;
    let opts = GridFillOptions {
        method: parse_method(method, length_scale_rad, blend_alpha, blend_length_rad)?,
        init_mode: parsed_init.mode,
        tol: parse_tol(rtol, atol)?,
        max_iter: parse_max_iter(max_iter)?,
        omega: validate_omega(omega)?,
    };
    Ok((opts, parsed_init.global_mean))
}

fn iter_estimate(max_iter: MaxIterSpec) -> usize {
    match max_iter {
        MaxIterSpec::Auto => 100,
        MaxIterSpec::Fixed(n) => (n.min(100)) as usize,
    }
}

fn borrow_1d_f64<'py>(arr: &'py PyReadonlyArray1<'py, f64>) -> PyResult<Cow<'py, [f64]>> {
    if arr.is_c_contiguous() {
        Ok(Cow::Borrowed(arr.as_slice()?))
    } else {
        Ok(Cow::Owned(arr.as_array().iter().copied().collect()))
    }
}

fn parse_pl(pl: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(arr32) = pl.extract::<PyReadonlyArray1<'_, i32>>() {
        return arr32
            .as_array()
            .iter()
            .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("pl entries must be >= 0")))
            .collect();
    }
    if let Ok(arr64) = pl.extract::<PyReadonlyArray1<'_, i64>>() {
        return arr64
            .as_array()
            .iter()
            .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("pl entries must be >= 0")))
            .collect();
    }
    if let Ok(seq) = pl.extract::<Vec<isize>>() {
        return seq
            .into_iter()
            .map(|v| usize::try_from(v).map_err(|_| PyValueError::new_err("pl entries must be >= 0")))
            .collect();
    }
    Err(PyTypeError::new_err(
        "pl must be a 1D integer array or sequence",
    ))
}

enum MaskHolder<'py> {
    Borrowed(PyReadonlyArrayDyn<'py, i32>),
    Owned(Vec<i32>),
}

impl<'py> MaskHolder<'py> {
    fn as_slice(&self) -> PyResult<&[i32]> {
        match self {
            Self::Borrowed(arr) => Ok(arr.as_slice()?),
            Self::Owned(vec) => Ok(vec.as_slice()),
        }
    }
}

fn extract_mask_slice<'py>(
    obj: &'py Bound<'py, PyAny>,
    expected_shape: Option<&[usize]>,
    tail_shape: &[usize],
    label: &str,
) -> PyResult<MaskHolder<'py>> {
    let check_shape = |m_shape: &[usize]| -> PyResult<()> {
        if let Some(full) = expected_shape {
            if m_shape != full && m_shape != tail_shape {
                return Err(PyValueError::new_err(format!(
                    "{label} shape {:?} does not match grid shape {:?} (or trailing {:?})",
                    m_shape, full, tail_shape
                )));
            }
        } else if m_shape != tail_shape {
            return Err(PyValueError::new_err(format!(
                "{label} shape {:?} does not match expected shape {:?}",
                m_shape, tail_shape
            )));
        }
        Ok(())
    };

    if let Ok(m32) = obj.extract::<PyReadonlyArrayDyn<'py, i32>>() {
        check_shape(m32.shape())?;
        return if m32.is_c_contiguous() {
            Ok(MaskHolder::Borrowed(m32))
        } else {
            Ok(MaskHolder::Owned(m32.as_array().iter().copied().collect()))
        };
    }
    if let Ok(mu8) = obj.extract::<PyReadonlyArrayDyn<'py, u8>>() {
        check_shape(mu8.shape())?;
        return Ok(MaskHolder::Owned(
            mu8.as_array().iter().map(|&v| i32::from(v != 0)).collect(),
        ));
    }
    if let Ok(mbool) = obj.extract::<PyReadonlyArrayDyn<'py, bool>>() {
        check_shape(mbool.shape())?;
        return Ok(MaskHolder::Owned(
            mbool.as_array().iter().map(|&v| i32::from(v)).collect(),
        ));
    }
    if let Ok(mi64) = obj.extract::<PyReadonlyArrayDyn<'py, i64>>() {
        check_shape(mi64.shape())?;
        return Ok(MaskHolder::Owned(
            mi64.as_array().iter().map(|&v| i32::from(v != 0)).collect(),
        ));
    }
    Err(PyTypeError::new_err(format!(
        "{label} must be a numpy bool, uint8, int32, or int64 array"
    )))
}

fn extract_opt_mask_dyn<'py>(
    masks: Option<&'py Bound<'py, PyAny>>,
    g_shape: &[usize],
    trailing_ndim: usize,
    label: &str,
) -> PyResult<Option<MaskHolder<'py>>> {
    match masks {
        None => Ok(None),
        Some(obj) if obj.is_none() => Ok(None),
        Some(obj) => {
            let tail_shape = &g_shape[g_shape.len() - trailing_ndim..];
            Ok(Some(extract_mask_slice(obj, Some(g_shape), tail_shape, label)?))
        }
    }
}

fn split_leading_spatial(shape: &[usize], op: &str) -> PyResult<(usize, usize, usize, bool)> {
    if shape.len() < 2 {
        return Err(PyValueError::new_err(format!(
            "{op} expects at least 2 dimensions (..., nlat, nlon), got {:?}",
            shape
        )));
    }
    let nlat = shape[shape.len() - 2];
    let nlon = shape[shape.len() - 1];
    let nt: usize = shape[..shape.len() - 2].iter().product();
    Ok((nt, nlat, nlon, shape.len() > 2))
}

fn split_leading_reduced(shape: &[usize], npoints: usize, op: &str) -> PyResult<(usize, bool)> {
    if shape.is_empty() || shape[shape.len() - 1] != npoints {
        return Err(PyValueError::new_err(format!(
            "{op} expects trailing dimension {npoints}, got {:?}",
            shape
        )));
    }
    let nt: usize = shape[..shape.len() - 1].iter().product();
    Ok((nt, shape.len() > 1))
}

fn info_to_pydict<'py>(py: Python<'py>, info: &GridFillInfo) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("converged", info.converged)?;
    d.set_item("n_iter", info.n_iter)?;
    d.set_item("rel_residual", info.rel_residual)?;
    d.set_item("abs_residual", info.abs_residual)?;
    d.set_item("est_error", info.est_error)?;
    d.set_item("gap_radius", info.gap_radius)?;
    d.set_item("omega_used", info.omega_used)?;
    d.set_item("n_missing", info.n_missing)?;
    Ok(d.unbind())
}

fn infos_to_py(py: Python<'_>, infos: Vec<GridFillInfo>, is_batched: bool) -> PyResult<Py<PyAny>> {
    if !is_batched && infos.len() == 1 {
        return Ok(info_to_pydict(py, &infos[0])?.into_any());
    }
    let mut dicts = Vec::with_capacity(infos.len());
    for info in &infos {
        dicts.push(info_to_pydict(py, info)?);
    }
    let list = PyList::new(py, dicts)?;
    Ok(list.into_any().unbind())
}

fn slice_global_valid_mean<T: GridFillFloat>(grid: &[T], mask: Option<&[i32]>) -> f64 {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    match mask {
        Some(m) => {
            for (&val, &mk) in grid.iter().zip(m.iter()) {
                if mk == 0 {
                    let vf = val.to_f64();
                    if vf.is_finite() {
                        sum += vf;
                        count += 1;
                    }
                }
            }
        }
        None => {
            for &val in grid {
                let vf = val.to_f64();
                if vf.is_finite() {
                    sum += vf;
                    count += 1;
                }
            }
        }
    }
    if count > 0 {
        sum / (count as f64)
    } else {
        0.0
    }
}

fn slice_scale_and_missing<T: GridFillFloat>(grid: &[T], mask: Option<&[i32]>) -> (f64, usize) {
    let mut n = 0usize;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut max_abs = 0.0_f64;
    let mut n_missing = 0usize;
    match mask {
        Some(m) => {
            for (&val, &mk) in grid.iter().zip(m.iter()) {
                if mk != 0 {
                    n_missing += 1;
                    continue;
                }
                let vf = val.to_f64();
                if vf.is_finite() {
                    n += 1;
                    let delta = vf - mean;
                    mean += delta / (n as f64);
                    let delta2 = vf - mean;
                    m2 += delta * delta2;
                    let a = vf.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
            }
        }
        None => {
            for &val in grid {
                let vf = val.to_f64();
                if vf.is_finite() {
                    n += 1;
                    let delta = vf - mean;
                    mean += delta / (n as f64);
                    let delta2 = vf - mean;
                    m2 += delta * delta2;
                    let a = vf.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                } else {
                    n_missing += 1;
                }
            }
        }
    }
    if n == 0 {
        return (1.0, n_missing);
    }
    let std_dev = if n > 1 { (m2 / (n as f64)).sqrt() } else { 0.0 };
    let scale = std_dev.max(1e-12 * max_abs).max(1e-30);
    (scale, n_missing)
}

fn build_nan_mask<T: GridFillFloat>(grid: &[T]) -> Vec<i32> {
    grid.iter().map(|v| i32::from(!v.is_finite())).collect()
}

fn fill_spherical_batch_with_global_mean<T: GridFillFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    nlat: usize,
    nlon: usize,
    colat_rad: &[f64],
    opts: &GridFillOptions,
) -> Result<Vec<GridFillInfo>, String> {
    let plane = nlat * nlon;
    if grids.len() < nt * plane {
        return Err("grids buffer shorter than nt * nlat * nlon".to_string());
    }
    if nt == 0 {
        return spherical_fill_batch(grids, masks, 0, nlat, nlon, colat_rad, opts);
    }
    let mut infos = Vec::with_capacity(nt);
    for (k, g_slice) in grids[..nt * plane].chunks_mut(plane).enumerate() {
        let m_k: Cow<'_, [i32]> = match masks {
            Some(m) if m.len() == plane => Cow::Borrowed(m),
            Some(m) => Cow::Borrowed(&m[k * plane..(k + 1) * plane]),
            None => Cow::Owned(build_nan_mask(g_slice)),
        };
        let mean = slice_global_valid_mean(g_slice, Some(&m_k));
        let mut s_opts = *opts;
        s_opts.init_mode = InitMode::Constant(mean);
        let plan = SphericalGridFillPlan::new(nlat, nlon, colat_rad, &m_k)?;
        infos.push(plan.fill_slice(g_slice, &s_opts)?);
    }
    Ok(infos)
}

fn fill_reduced_batch_with_global_mean<T: GridFillFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    pl: &[usize],
    colat_rad: &[f64],
    opts: &GridFillOptions,
) -> Result<Vec<GridFillInfo>, String> {
    let npoints: usize = pl.iter().sum();
    if grids.len() < nt * npoints {
        return Err("grids buffer shorter than nt * sum(pl)".to_string());
    }
    if nt == 0 {
        return reduced_gaussian_fill_batch(grids, masks, 0, pl, colat_rad, opts);
    }
    let mut infos = Vec::with_capacity(nt);
    for (k, g_slice) in grids[..nt * npoints].chunks_mut(npoints).enumerate() {
        let m_k: Cow<'_, [i32]> = match masks {
            Some(m) if m.len() == npoints => Cow::Borrowed(m),
            Some(m) => Cow::Borrowed(&m[k * npoints..(k + 1) * npoints]),
            None => Cow::Owned(build_nan_mask(g_slice)),
        };
        let mean = slice_global_valid_mean(g_slice, Some(&m_k));
        let mut s_opts = *opts;
        s_opts.init_mode = InitMode::Constant(mean);
        let plan = ReducedGridFillPlan::new(pl, colat_rad, &m_k)?;
        infos.push(plan.fill_slice(g_slice, &s_opts)?);
    }
    Ok(infos)
}

fn dispatch_regular_scalar<'py, T: GridFillFloat + Element>(
    py: Python<'py>,
    grids: &Bound<'py, PyAny>,
    masks: Option<&'py Bound<'py, PyAny>>,
    colat: &[f64],
    opts: &GridFillOptions,
    use_global_mean: bool,
) -> PyResult<Option<Py<PyAny>>> {
    let Ok(mut arr) = grids.extract::<PyReadwriteArrayDyn<'py, T>>() else {
        return Ok(None);
    };
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "fill_regular expects a C-contiguous float32 or float64 writable NumPy array",
        ));
    }
    let shape = arr.shape().to_vec();
    let (nt, nlat, nlon, is_batched) = split_leading_spatial(&shape, "fill_regular")?;
    let mask_holder = extract_opt_mask_dyn(masks, &shape, 2, "masks")?;
    let g_slice = arr.as_slice_mut()?;
    let m_ref = mask_holder.as_ref().map(|h| h.as_slice()).transpose()?;
    let work = (nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
    let infos = maybe_detach(py, work >= PAR_WORK_THRESHOLD, || {
        if use_global_mean {
            fill_spherical_batch_with_global_mean(g_slice, m_ref, nt, nlat, nlon, colat, opts)
        } else {
            spherical_fill_batch(g_slice, m_ref, nt, nlat, nlon, colat, opts)
        }
    })
    .map_err(PyValueError::new_err)?;
    Ok(Some(infos_to_py(py, infos, is_batched)?))
}

#[allow(clippy::too_many_arguments)]
fn dispatch_regular_uv<'py, T: GridFillFloat + Element>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    masks: Option<&'py Bound<'py, PyAny>>,
    masks_u: Option<&'py Bound<'py, PyAny>>,
    masks_v: Option<&'py Bound<'py, PyAny>>,
    colat: &[f64],
    lon: &[f64],
    opts: &GridFillOptions,
) -> PyResult<Option<Py<PyAny>>> {
    let (Ok(mut u_arr), Ok(mut v_arr)) = (
        u.extract::<PyReadwriteArrayDyn<'py, T>>(),
        v.extract::<PyReadwriteArrayDyn<'py, T>>(),
    ) else {
        return Ok(None);
    };
    if !u_arr.is_c_contiguous() || !v_arr.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "fill_regular_uv expects C-contiguous float32 or float64 writable NumPy arrays",
        ));
    }
    let shape = u_arr.shape().to_vec();
    if v_arr.shape() != shape.as_slice() {
        return Err(PyValueError::new_err("u and v shapes must match"));
    }
    let (nt, nlat, nlon, is_batched) = split_leading_spatial(&shape, "fill_regular_uv")?;
    let m_shared = extract_opt_mask_dyn(masks, &shape, 2, "masks")?;
    let m_u = extract_opt_mask_dyn(masks_u, &shape, 2, "masks_u")?;
    let m_v = extract_opt_mask_dyn(masks_v, &shape, 2, "masks_v")?;
    let m_shared_sl = m_shared.as_ref().map(|h| h.as_slice()).transpose()?;
    let m_u_sl = m_u.as_ref().map(|h| h.as_slice()).transpose()?;
    let m_v_sl = m_v.as_ref().map(|h| h.as_slice()).transpose()?;
    let mu_ref = m_u_sl.or(m_shared_sl);
    let mv_ref = m_v_sl.or(m_shared_sl);
    let u_slice = u_arr.as_slice_mut()?;
    let v_slice = v_arr.as_slice_mut()?;
    let work = (3 * nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
    let infos = maybe_detach(py, work >= PAR_WORK_THRESHOLD, || {
        spherical_fill_uv_batch(u_slice, v_slice, mu_ref, mv_ref, nt, nlat, nlon, colat, lon, opts)
    })
    .map_err(PyValueError::new_err)?;
    Ok(Some(infos_to_py(py, infos, is_batched)?))
}

fn dispatch_reduced_scalar<'py, T: GridFillFloat + Element>(
    py: Python<'py>,
    grids: &Bound<'py, PyAny>,
    masks: Option<&'py Bound<'py, PyAny>>,
    pl_vec: &[usize],
    npoints: usize,
    colat: &[f64],
    opts: &GridFillOptions,
    use_global_mean: bool,
) -> PyResult<Option<Py<PyAny>>> {
    let Ok(mut arr) = grids.extract::<PyReadwriteArrayDyn<'py, T>>() else {
        return Ok(None);
    };
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "fill_reduced expects a C-contiguous float32 or float64 writable NumPy array",
        ));
    }
    let shape = arr.shape().to_vec();
    let (nt, is_batched) = split_leading_reduced(&shape, npoints, "fill_reduced")?;
    let mask_holder = extract_opt_mask_dyn(masks, &shape, 1, "masks")?;
    let g_slice = arr.as_slice_mut()?;
    let m_ref = mask_holder.as_ref().map(|h| h.as_slice()).transpose()?;
    let work = (nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
    let infos = maybe_detach(py, work >= PAR_WORK_THRESHOLD, || {
        if use_global_mean {
            fill_reduced_batch_with_global_mean(g_slice, m_ref, nt, pl_vec, colat, opts)
        } else {
            reduced_gaussian_fill_batch(g_slice, m_ref, nt, pl_vec, colat, opts)
        }
    })
    .map_err(PyValueError::new_err)?;
    Ok(Some(infos_to_py(py, infos, is_batched)?))
}

#[allow(clippy::too_many_arguments)]
fn dispatch_reduced_uv<'py, T: GridFillFloat + Element>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    masks: Option<&'py Bound<'py, PyAny>>,
    masks_u: Option<&'py Bound<'py, PyAny>>,
    masks_v: Option<&'py Bound<'py, PyAny>>,
    pl_vec: &[usize],
    npoints: usize,
    colat: &[f64],
    lon: Option<&[f64]>,
    opts: &GridFillOptions,
) -> PyResult<Option<Py<PyAny>>> {
    let (Ok(mut u_arr), Ok(mut v_arr)) = (
        u.extract::<PyReadwriteArrayDyn<'py, T>>(),
        v.extract::<PyReadwriteArrayDyn<'py, T>>(),
    ) else {
        return Ok(None);
    };
    if !u_arr.is_c_contiguous() || !v_arr.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "fill_reduced_uv expects C-contiguous float32 or float64 writable NumPy arrays",
        ));
    }
    let shape = u_arr.shape().to_vec();
    if v_arr.shape() != shape.as_slice() {
        return Err(PyValueError::new_err("u and v shapes must match"));
    }
    let (nt, is_batched) = split_leading_reduced(&shape, npoints, "fill_reduced_uv")?;
    let m_shared = extract_opt_mask_dyn(masks, &shape, 1, "masks")?;
    let m_u = extract_opt_mask_dyn(masks_u, &shape, 1, "masks_u")?;
    let m_v = extract_opt_mask_dyn(masks_v, &shape, 1, "masks_v")?;
    let m_shared_sl = m_shared.as_ref().map(|h| h.as_slice()).transpose()?;
    let m_u_sl = m_u.as_ref().map(|h| h.as_slice()).transpose()?;
    let m_v_sl = m_v.as_ref().map(|h| h.as_slice()).transpose()?;
    let mu_ref = m_u_sl.or(m_shared_sl);
    let mv_ref = m_v_sl.or(m_shared_sl);
    let u_slice = u_arr.as_slice_mut()?;
    let v_slice = v_arr.as_slice_mut()?;
    let work = (3 * nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
    let infos = maybe_detach(py, work >= PAR_WORK_THRESHOLD, || {
        reduced_gaussian_fill_uv_batch(
            u_slice, v_slice, mu_ref, mv_ref, nt, pl_vec, colat, lon, opts,
        )
    })
    .map_err(PyValueError::new_err)?;
    Ok(Some(infos_to_py(py, infos, is_batched)?))
}

/// Spherical-metric PDE fill (`harmonic`, `biharmonic`, `blend`, `screened`) on regular or full
/// Gaussian grids `(..., nlat, nlon)` (`float32` or `float64`, C-contiguous).
#[pyfunction]
#[pyo3(signature = (
    grids,
    colat_rad,
    masks=None,
    method="harmonic",
    init_mode="zonal_mean",
    initial_value=0.0,
    rtol=None,
    atol=None,
    max_iter=None,
    omega=None,
    length_scale_rad=None,
    blend_alpha=0.5,
    blend_length_rad=0.05
))]
#[allow(clippy::too_many_arguments)]
fn fill_regular<'py>(
    py: Python<'py>,
    grids: &Bound<'py, PyAny>,
    colat_rad: PyReadonlyArray1<'py, f64>,
    masks: Option<&Bound<'py, PyAny>>,
    method: &str,
    init_mode: &str,
    initial_value: f64,
    rtol: Option<&Bound<'py, PyAny>>,
    atol: Option<f64>,
    max_iter: Option<&Bound<'py, PyAny>>,
    omega: Option<f64>,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
) -> PyResult<Py<PyAny>> {
    let colat = borrow_1d_f64(&colat_rad)?;
    let (opts, use_global_mean) = build_options(
        method,
        init_mode,
        initial_value,
        rtol,
        atol,
        max_iter,
        omega,
        length_scale_rad,
        blend_alpha,
        blend_length_rad,
    )?;

    if let Some(res) = dispatch_regular_scalar::<f64>(py, grids, masks, &colat, &opts, use_global_mean)? {
        return Ok(res);
    }
    if let Some(res) = dispatch_regular_scalar::<f32>(py, grids, masks, &colat, &opts, use_global_mean)? {
        return Ok(res);
    }
    Err(PyTypeError::new_err(
        "fill_regular expects a C-contiguous float32 or float64 writable NumPy array",
    ))
}

/// 3D Cartesian `(Vx, Vy, Vz)` tangent-projected vector wind fill on regular or full Gaussian
/// grids `(..., nlat, nlon)` (`float32` or `float64`, C-contiguous).
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    colat_rad,
    lon_rad,
    masks=None,
    masks_u=None,
    masks_v=None,
    method="harmonic",
    init_mode="zonal_mean",
    initial_value=0.0,
    rtol=None,
    atol=None,
    max_iter=None,
    omega=None,
    length_scale_rad=None,
    blend_alpha=0.5,
    blend_length_rad=0.05
))]
#[allow(clippy::too_many_arguments)]
fn fill_regular_uv<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    colat_rad: PyReadonlyArray1<'py, f64>,
    lon_rad: PyReadonlyArray1<'py, f64>,
    masks: Option<&Bound<'py, PyAny>>,
    masks_u: Option<&Bound<'py, PyAny>>,
    masks_v: Option<&Bound<'py, PyAny>>,
    method: &str,
    init_mode: &str,
    initial_value: f64,
    rtol: Option<&Bound<'py, PyAny>>,
    atol: Option<f64>,
    max_iter: Option<&Bound<'py, PyAny>>,
    omega: Option<f64>,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
) -> PyResult<Py<PyAny>> {
    let colat = borrow_1d_f64(&colat_rad)?;
    let lon = borrow_1d_f64(&lon_rad)?;
    let (opts, _use_global_mean) = build_options(
        method,
        init_mode,
        initial_value,
        rtol,
        atol,
        max_iter,
        omega,
        length_scale_rad,
        blend_alpha,
        blend_length_rad,
    )?;

    if let Some(res) = dispatch_regular_uv::<f64>(py, u, v, masks, masks_u, masks_v, &colat, &lon, &opts)? {
        return Ok(res);
    }
    if let Some(res) = dispatch_regular_uv::<f32>(py, u, v, masks, masks_u, masks_v, &colat, &lon, &opts)? {
        return Ok(res);
    }
    Err(PyTypeError::new_err(
        "fill_regular_uv expects matching C-contiguous float32 or float64 writable NumPy arrays",
    ))
}

/// Spherical-metric PDE fill on packed reduced Gaussian grids `(..., sum(pl))`
/// (`float32` or `float64`, C-contiguous).
#[pyfunction]
#[pyo3(signature = (
    grids,
    pl,
    colat_rad,
    masks=None,
    method="harmonic",
    init_mode="zonal_mean",
    initial_value=0.0,
    rtol=None,
    atol=None,
    max_iter=None,
    omega=None,
    length_scale_rad=None,
    blend_alpha=0.5,
    blend_length_rad=0.05
))]
#[allow(clippy::too_many_arguments)]
fn fill_reduced<'py>(
    py: Python<'py>,
    grids: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    colat_rad: PyReadonlyArray1<'py, f64>,
    masks: Option<&Bound<'py, PyAny>>,
    method: &str,
    init_mode: &str,
    initial_value: f64,
    rtol: Option<&Bound<'py, PyAny>>,
    atol: Option<f64>,
    max_iter: Option<&Bound<'py, PyAny>>,
    omega: Option<f64>,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
) -> PyResult<Py<PyAny>> {
    let pl_vec = parse_pl(pl)?;
    let npoints: usize = pl_vec.iter().sum();
    let colat = borrow_1d_f64(&colat_rad)?;
    let (opts, use_global_mean) = build_options(
        method,
        init_mode,
        initial_value,
        rtol,
        atol,
        max_iter,
        omega,
        length_scale_rad,
        blend_alpha,
        blend_length_rad,
    )?;

    if let Some(res) = dispatch_reduced_scalar::<f64>(
        py,
        grids,
        masks,
        &pl_vec,
        npoints,
        &colat,
        &opts,
        use_global_mean,
    )? {
        return Ok(res);
    }
    if let Some(res) = dispatch_reduced_scalar::<f32>(
        py,
        grids,
        masks,
        &pl_vec,
        npoints,
        &colat,
        &opts,
        use_global_mean,
    )? {
        return Ok(res);
    }
    Err(PyTypeError::new_err(
        "fill_reduced expects a C-contiguous float32 or float64 writable NumPy array",
    ))
}

/// 3D Cartesian `(Vx, Vy, Vz)` tangent-projected vector wind fill on packed reduced Gaussian
/// grids `(..., sum(pl))` (`float32` or `float64`, C-contiguous).
#[pyfunction]
#[pyo3(signature = (
    u,
    v,
    pl,
    colat_rad,
    masks=None,
    masks_u=None,
    masks_v=None,
    lon_rad=None,
    method="harmonic",
    init_mode="zonal_mean",
    initial_value=0.0,
    rtol=None,
    atol=None,
    max_iter=None,
    omega=None,
    length_scale_rad=None,
    blend_alpha=0.5,
    blend_length_rad=0.05
))]
#[allow(clippy::too_many_arguments)]
fn fill_reduced_uv<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    colat_rad: PyReadonlyArray1<'py, f64>,
    masks: Option<&Bound<'py, PyAny>>,
    masks_u: Option<&Bound<'py, PyAny>>,
    masks_v: Option<&Bound<'py, PyAny>>,
    lon_rad: Option<PyReadonlyArray1<'py, f64>>,
    method: &str,
    init_mode: &str,
    initial_value: f64,
    rtol: Option<&Bound<'py, PyAny>>,
    atol: Option<f64>,
    max_iter: Option<&Bound<'py, PyAny>>,
    omega: Option<f64>,
    length_scale_rad: Option<f64>,
    blend_alpha: f64,
    blend_length_rad: f64,
) -> PyResult<Py<PyAny>> {
    let pl_vec = parse_pl(pl)?;
    let npoints: usize = pl_vec.iter().sum();
    let colat = borrow_1d_f64(&colat_rad)?;
    let lon_cow = match lon_rad {
        Some(ref l) => Some(borrow_1d_f64(l)?),
        None => None,
    };
    let (opts, _use_global_mean) = build_options(
        method,
        init_mode,
        initial_value,
        rtol,
        atol,
        max_iter,
        omega,
        length_scale_rad,
        blend_alpha,
        blend_length_rad,
    )?;

    if let Some(res) = dispatch_reduced_uv::<f64>(
        py,
        u,
        v,
        masks,
        masks_u,
        masks_v,
        &pl_vec,
        npoints,
        &colat,
        lon_cow.as_deref(),
        &opts,
    )? {
        return Ok(res);
    }
    if let Some(res) = dispatch_reduced_uv::<f32>(
        py,
        u,
        v,
        masks,
        masks_u,
        masks_v,
        &pl_vec,
        npoints,
        &colat,
        lon_cow.as_deref(),
        &opts,
    )? {
        return Ok(res);
    }
    Err(PyTypeError::new_err(
        "fill_reduced_uv expects matching C-contiguous float32 or float64 writable NumPy arrays",
    ))
}

fn run_poisson_typed<T: GridFillFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    nlat: usize,
    nlon: usize,
    opts: &PoissonOptions,
    use_global_mean: bool,
) -> Result<Vec<GridFillInfo>, String> {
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
        return Ok(Vec::new());
    }

    let mut scales = Vec::with_capacity(nt);
    let mut n_missings = Vec::with_capacity(nt);
    let mut gap_radii = Vec::with_capacity(nt);

    let shared_m: Option<&[i32]> = match masks {
        Some(m) if m.len() == plane => Some(m),
        Some(m) if nt == 1 || (1..nt).all(|k| m[k * plane..(k + 1) * plane] == m[..plane]) => {
            Some(&m[..plane])
        }
        _ => None,
    };
    let shared_gap = shared_m.map(|m| compute_gap_radius_2d(m, nlat, nlon, opts.cyclic));

    for k in 0..nt {
        let g_k = &grids[k * plane..(k + 1) * plane];
        let m_k_opt = match shared_m {
            Some(m) => Some(Cow::Borrowed(m)),
            None => masks.map(|m| Cow::Borrowed(&m[k * plane..(k + 1) * plane])),
        };
        let (sc, nm) = slice_scale_and_missing(g_k, m_k_opt.as_deref());
        scales.push(sc);
        n_missings.push(nm);
        let gr = if let Some(sg) = shared_gap {
            sg
        } else if let Some(ref mk) = m_k_opt {
            compute_gap_radius_2d(mk, nlat, nlon, opts.cyclic)
        } else {
            let derived = build_nan_mask(g_k);
            compute_gap_radius_2d(&derived, nlat, nlon, opts.cyclic)
        };
        gap_radii.push(gr);
    }

    let (numiter, resmax) = if use_global_mean {
        let mut ni = vec![0_u32; nt];
        let mut rm = vec![0.0_f64; nt];
        let solve_one = |(k, g_slice, n_out, r_out): (usize, &mut [T], &mut u32, &mut f64)| {
            let m_owned: Vec<i32>;
            let m_slice: &[i32] = match masks {
                Some(m) if m.len() == plane => m,
                Some(m) => &m[k * plane..(k + 1) * plane],
                None => {
                    m_owned = build_nan_mask(g_slice);
                    &m_owned
                }
            };
            let mean = slice_global_valid_mean(g_slice, Some(m_slice));
            let mut s_opts = *opts;
            s_opts.init_mode = InitMode::Constant(mean);
            if let Some(g64) = T::as_f64_slice_mut(g_slice) {
                let (it, rs) = poisson_fill_slice_inplace_with_const(
                    g64, m_slice, nlat, nlon, &s_opts, mean,
                )
                .expect("validated dims");
                *n_out = it;
                *r_out = rs;
            } else {
                let mut work: Vec<f64> = g_slice.iter().map(|v| v.to_f64()).collect();
                let (it, rs) = poisson_fill_slice_inplace_with_const(
                    &mut work, m_slice, nlat, nlon, &s_opts, mean,
                )
                .expect("validated dims");
                *n_out = it;
                *r_out = rs;
                for (dst, (&w, &mk)) in g_slice.iter_mut().zip(work.iter().zip(m_slice.iter())) {
                    if mk != 0 {
                        *dst = T::from_f64(w);
                    }
                }
            }
        };
        if nt >= 2 && nt * plane >= PAR_WORK_THRESHOLD {
            grids[..nt * plane]
                .par_chunks_mut(plane)
                .enumerate()
                .zip(ni.par_iter_mut())
                .zip(rm.par_iter_mut())
                .for_each(|(((k, g), n_out), r_out)| solve_one((k, g, n_out, r_out)));
        } else {
            for ((k, g), (n_out, r_out)) in grids[..nt * plane]
                .chunks_mut(plane)
                .enumerate()
                .zip(ni.iter_mut().zip(rm.iter_mut()))
            {
                solve_one((k, g, n_out, r_out));
            }
        }
        (ni, rm)
    } else {
        poisson_fill_corder(grids, masks, nt, nlat, nlon, opts)?
    };

    let mut infos = Vec::with_capacity(nt);
    for k in 0..nt {
        let nm = n_missings[k];
        let abs_res = resmax[k];
        let rel_res = if nm == 0 { 0.0 } else { abs_res / scales[k] };
        let converged = nm == 0 || abs_res <= opts.tolerance;
        infos.push(GridFillInfo {
            converged,
            n_iter: numiter[k],
            rel_residual: rel_res,
            abs_residual: abs_res,
            est_error: abs_res,
            gap_radius: gap_radii[k],
            omega_used: opts.relaxc,
            n_missing: nm,
        });
    }
    Ok(infos)
}

fn dispatch_poisson<'py, T: GridFillFloat + Element>(
    py: Python<'py>,
    grids: &Bound<'py, PyAny>,
    masks: Option<&'py Bound<'py, PyAny>>,
    opts: &PoissonOptions,
    use_global_mean: bool,
) -> PyResult<Option<Py<PyAny>>> {
    let Ok(mut arr) = grids.extract::<PyReadwriteArrayDyn<'py, T>>() else {
        return Ok(None);
    };
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "fill_poisson expects a C-contiguous float32 or float64 writable NumPy array",
        ));
    }
    let shape = arr.shape().to_vec();
    let (nt, nlat, nlon, is_batched) = split_leading_spatial(&shape, "fill_poisson")?;
    let mask_holder = extract_opt_mask_dyn(masks, &shape, 2, "masks")?;
    let g_slice = arr.as_slice_mut()?;
    let m_ref = mask_holder.as_ref().map(|h| h.as_slice()).transpose()?;
    let work = (nt * nlat * nlon).saturating_mul(opts.itermax.min(100) as usize);
    let infos = maybe_detach(py, work >= PAR_WORK_THRESHOLD, || {
        run_poisson_typed(g_slice, m_ref, nt, nlat, nlon, opts, use_global_mean)
    })
    .map_err(PyValueError::new_err)?;
    Ok(Some(infos_to_py(py, infos, is_batched)?))
}

/// Planar 5-point Poisson SOR fill (compatible with `ajdawson/gridfill`) on `(..., nlat, nlon)` C-contiguous `float32`/`float64` grids.
#[pyfunction]
#[pyo3(signature = (
    grids,
    masks=None,
    relaxc=0.6,
    tolerance=1e-4,
    itermax=500,
    cyclic=true,
    init_mode="zonal_mean",
    initial_value=0.0
))]
#[allow(clippy::too_many_arguments)]
fn fill_poisson<'py>(
    py: Python<'py>,
    grids: &Bound<'py, PyAny>,
    masks: Option<&Bound<'py, PyAny>>,
    relaxc: f64,
    tolerance: f64,
    itermax: u32,
    cyclic: bool,
    init_mode: &str,
    initial_value: f64,
) -> PyResult<Py<PyAny>> {
    if !relaxc.is_finite() || relaxc <= 0.0 || relaxc >= 2.0 {
        return Err(PyValueError::new_err(format!(
            "relaxc must lie in (0, 2), got {relaxc}"
        )));
    }
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(PyValueError::new_err(format!(
            "tolerance must be finite and >= 0, got {tolerance}"
        )));
    }
    let parsed_init = parse_init_mode(init_mode, initial_value)?;
    let opts = PoissonOptions {
        relaxc,
        tolerance,
        itermax,
        cyclic,
        init_mode: parsed_init.mode,
    };

    if let Some(res) = dispatch_poisson::<f64>(py, grids, masks, &opts, parsed_init.global_mean)? {
        return Ok(res);
    }
    if let Some(res) = dispatch_poisson::<f32>(py, grids, masks, &opts, parsed_init.global_mean)? {
        return Ok(res);
    }
    Err(PyTypeError::new_err(
        "fill_poisson expects a C-contiguous float32 or float64 writable NumPy array",
    ))
}

#[allow(clippy::too_many_arguments)]
fn resolve_plan_override(
    base_opts: GridFillOptions,
    base_global_mean: bool,
    method: Option<&str>,
    init_mode: Option<&str>,
    initial_value: Option<f64>,
    rtol: Option<&Bound<'_, PyAny>>,
    atol: Option<f64>,
    max_iter: Option<&Bound<'_, PyAny>>,
    omega: Option<f64>,
    length_scale_rad: Option<f64>,
    blend_alpha: Option<f64>,
    blend_length_rad: Option<f64>,
) -> PyResult<(GridFillOptions, bool)> {
    let mut opts = base_opts;
    let mut use_global_mean = base_global_mean;

    if method.is_some()
        || length_scale_rad.is_some()
        || blend_alpha.is_some()
        || blend_length_rad.is_some()
    {
        let m_str = method.unwrap_or(match base_opts.method {
            FillMethod::Harmonic => "harmonic",
            FillMethod::Biharmonic => "biharmonic",
            FillMethod::Blend { .. } => "blend",
            FillMethod::Screened { .. } => "screened",
        });
        let (def_ls, def_ba, def_bl) = match base_opts.method {
            FillMethod::Blend {
                alpha,
                length_scale_rad,
            } => (None, alpha, length_scale_rad),
            FillMethod::Screened { length_scale_rad } => (Some(length_scale_rad), 0.5, 0.05),
            _ => (None, 0.5, 0.05),
        };
        opts.method = parse_method(
            m_str,
            length_scale_rad.or(def_ls),
            blend_alpha.unwrap_or(def_ba),
            blend_length_rad.unwrap_or(def_bl),
        )?;
    }

    if let Some(im) = init_mode {
        let parsed = parse_init_mode(im, initial_value.unwrap_or(0.0))?;
        opts.init_mode = parsed.mode;
        use_global_mean = parsed.global_mean;
    } else if let Some(iv) = initial_value {
        if !iv.is_finite() {
            return Err(PyValueError::new_err(format!(
                "initial_value must be finite, got {iv}"
            )));
        }
        if matches!(opts.init_mode, InitMode::Constant(_)) {
            opts.init_mode = InitMode::Constant(iv);
        }
    }

    let rtol_set = rtol.is_some_and(|o| !o.is_none());
    if rtol_set || atol.is_some() {
        opts.tol = parse_tol(rtol, atol)?;
    }
    if max_iter.is_some_and(|o| !o.is_none()) {
        opts.max_iter = parse_max_iter(max_iter)?;
    }
    if omega.is_some() {
        opts.omega = validate_omega(omega)?;
    }

    Ok((opts, use_global_mean))
}

/// Reusable precomputed spherical regular/Gaussian grid-fill plan.
#[pyclass(frozen, module = "skybornspharm._spharm_rs.gridfill")]
struct SphericalPlan {
    inner: SphericalGridFillPlan,
    lon_rad: Vec<f64>,
    default_opts: GridFillOptions,
    default_global_mean: bool,
}

impl SphericalPlan {
    fn fill_typed<'py, T: GridFillFloat + Element>(
        &self,
        py: Python<'py>,
        grids: &Bound<'py, PyAny>,
        opts: &GridFillOptions,
        use_global_mean: bool,
    ) -> PyResult<Option<Py<PyAny>>> {
        let Ok(mut arr) = grids.extract::<PyReadwriteArrayDyn<'py, T>>() else {
            return Ok(None);
        };
        if !arr.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "SphericalPlan.fill expects C-contiguous float32 or float64 writable NumPy array",
            ));
        }
        let shape = arr.shape().to_vec();
        let (nt, nlat, nlon, is_batched) = split_leading_spatial(&shape, "SphericalPlan.fill")?;
        let (expected_lat, expected_lon) = (self.inner.nlat(), self.inner.nlon());
        if nlat != expected_lat || nlon != expected_lon {
            return Err(PyValueError::new_err(format!(
                "expected trailing shape ({expected_lat}, {expected_lon}), got ({nlat}, {nlon})"
            )));
        }
        let g_slice = arr.as_slice_mut()?;
        let work = (nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work >= PAR_WORK_THRESHOLD, || {
            if use_global_mean {
                let plane = nlat * nlon;
                let mask = self.inner.mask();
                let mut out = Vec::with_capacity(nt);
                for g_k in g_slice[..nt * plane].chunks_mut(plane) {
                    let mean = slice_global_valid_mean(g_k, Some(mask));
                    let mut s_opts = *opts;
                    s_opts.init_mode = InitMode::Constant(mean);
                    out.push(self.inner.fill_slice(g_k, &s_opts)?);
                }
                Ok(out)
            } else {
                self.inner.fill_batch(g_slice, nt, opts)
            }
        })
        .map_err(PyValueError::new_err)?;
        Ok(Some(infos_to_py(py, infos, is_batched)?))
    }

    fn fill_uv_typed<'py, T: GridFillFloat + Element>(
        &self,
        py: Python<'py>,
        u: &Bound<'py, PyAny>,
        v: &Bound<'py, PyAny>,
        lon: &[f64],
        opts: &GridFillOptions,
    ) -> PyResult<Option<Py<PyAny>>> {
        let (Ok(mut u_arr), Ok(mut v_arr)) = (
            u.extract::<PyReadwriteArrayDyn<'py, T>>(),
            v.extract::<PyReadwriteArrayDyn<'py, T>>(),
        ) else {
            return Ok(None);
        };
        if !u_arr.is_c_contiguous() || !v_arr.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "SphericalPlan.fill_uv expects C-contiguous float32 or float64 writable NumPy arrays",
            ));
        }
        let shape = u_arr.shape().to_vec();
        if v_arr.shape() != shape.as_slice() {
            return Err(PyValueError::new_err("u and v shapes must match"));
        }
        let (nt, nlat, nlon, is_batched) =
            split_leading_spatial(&shape, "SphericalPlan.fill_uv")?;
        let (expected_lat, expected_lon) = (self.inner.nlat(), self.inner.nlon());
        if nlat != expected_lat || nlon != expected_lon {
            return Err(PyValueError::new_err(format!(
                "expected trailing shape ({expected_lat}, {expected_lon}), got ({nlat}, {nlon})"
            )));
        }
        let u_slice = u_arr.as_slice_mut()?;
        let v_slice = v_arr.as_slice_mut()?;
        let work = (3 * nt * nlat * nlon).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work >= PAR_WORK_THRESHOLD, || {
            self.inner.fill_uv_batch(u_slice, v_slice, lon, nt, opts)
        })
        .map_err(PyValueError::new_err)?;
        Ok(Some(infos_to_py(py, infos, is_batched)?))
    }
}

#[pymethods]
impl SphericalPlan {
    #[new]
    #[pyo3(signature = (
        mask,
        colat_rad,
        lon_rad=None,
        method="harmonic",
        init_mode="zonal_mean",
        initial_value=0.0,
        rtol=None,
        atol=None,
        max_iter=None,
        omega=None,
        length_scale_rad=None,
        blend_alpha=0.5,
        blend_length_rad=0.05
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        mask: &Bound<'_, PyAny>,
        colat_rad: PyReadonlyArray1<'_, f64>,
        lon_rad: Option<PyReadonlyArray1<'_, f64>>,
        method: &str,
        init_mode: &str,
        initial_value: f64,
        rtol: Option<&Bound<'_, PyAny>>,
        atol: Option<f64>,
        max_iter: Option<&Bound<'_, PyAny>>,
        omega: Option<f64>,
        length_scale_rad: Option<f64>,
        blend_alpha: f64,
        blend_length_rad: f64,
    ) -> PyResult<Self> {
        let shape = mask
            .getattr("shape")
            .and_then(|s| s.extract::<Vec<usize>>())
            .map_err(|_| PyTypeError::new_err("mask must be a 2D numpy array"))?;
        if shape.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "mask for SphericalPlan must be 2D (nlat, nlon), got {:?}",
                shape
            )));
        }
        let (nlat, nlon) = (shape[0], shape[1]);
        let colat = borrow_1d_f64(&colat_rad)?;
        let mask_holder = extract_mask_slice(mask, None, &shape, "mask")?;
        let mask_sl = mask_holder.as_slice()?;
        let lons = match lon_rad {
            Some(ref lr) => {
                let s = borrow_1d_f64(lr)?;
                if s.len() != nlon {
                    return Err(PyValueError::new_err(format!(
                        "lon_rad length {} does not match nlon {nlon}",
                        s.len()
                    )));
                }
                s.into_owned()
            }
            None => (0..nlon)
                .map(|i| 2.0 * std::f64::consts::PI * (i as f64) / (nlon as f64))
                .collect(),
        };
        let (default_opts, default_global_mean) = build_options(
            method,
            init_mode,
            initial_value,
            rtol,
            atol,
            max_iter,
            omega,
            length_scale_rad,
            blend_alpha,
            blend_length_rad,
        )?;
        let inner = SphericalGridFillPlan::new(nlat, nlon, &colat, mask_sl)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            lon_rad: lons,
            default_opts,
            default_global_mean,
        })
    }

    #[getter]
    fn nlat(&self) -> usize {
        self.inner.nlat()
    }

    #[getter]
    fn nlon(&self) -> usize {
        self.inner.nlon()
    }

    #[getter]
    fn gap_radius(&self) -> u32 {
        self.inner.gap_radius()
    }

    #[getter]
    fn n_missing(&self) -> usize {
        self.inner.n_missing()
    }

    #[pyo3(signature = (
        grids,
        method=None,
        init_mode=None,
        initial_value=None,
        rtol=None,
        atol=None,
        max_iter=None,
        omega=None,
        length_scale_rad=None,
        blend_alpha=None,
        blend_length_rad=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fill<'py>(
        &self,
        py: Python<'py>,
        grids: &Bound<'py, PyAny>,
        method: Option<&str>,
        init_mode: Option<&str>,
        initial_value: Option<f64>,
        rtol: Option<&Bound<'py, PyAny>>,
        atol: Option<f64>,
        max_iter: Option<&Bound<'py, PyAny>>,
        omega: Option<f64>,
        length_scale_rad: Option<f64>,
        blend_alpha: Option<f64>,
        blend_length_rad: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let (opts, use_global_mean) = resolve_plan_override(
            self.default_opts,
            self.default_global_mean,
            method,
            init_mode,
            initial_value,
            rtol,
            atol,
            max_iter,
            omega,
            length_scale_rad,
            blend_alpha,
            blend_length_rad,
        )?;
        if let Some(res) = self.fill_typed::<f64>(py, grids, &opts, use_global_mean)? {
            return Ok(res);
        }
        if let Some(res) = self.fill_typed::<f32>(py, grids, &opts, use_global_mean)? {
            return Ok(res);
        }
        Err(PyTypeError::new_err(
            "SphericalPlan.fill expects C-contiguous float32 or float64 writable NumPy array",
        ))
    }

    #[pyo3(signature = (
        u,
        v,
        lon_rad=None,
        method=None,
        init_mode=None,
        initial_value=None,
        rtol=None,
        atol=None,
        max_iter=None,
        omega=None,
        length_scale_rad=None,
        blend_alpha=None,
        blend_length_rad=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fill_uv<'py>(
        &self,
        py: Python<'py>,
        u: &Bound<'py, PyAny>,
        v: &Bound<'py, PyAny>,
        lon_rad: Option<PyReadonlyArray1<'py, f64>>,
        method: Option<&str>,
        init_mode: Option<&str>,
        initial_value: Option<f64>,
        rtol: Option<&Bound<'py, PyAny>>,
        atol: Option<f64>,
        max_iter: Option<&Bound<'py, PyAny>>,
        omega: Option<f64>,
        length_scale_rad: Option<f64>,
        blend_alpha: Option<f64>,
        blend_length_rad: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let lon_cow: Cow<'_, [f64]> = match lon_rad {
            Some(ref lr) => borrow_1d_f64(lr)?,
            None => Cow::Borrowed(&self.lon_rad),
        };
        let (opts, _use_global_mean) = resolve_plan_override(
            self.default_opts,
            self.default_global_mean,
            method,
            init_mode,
            initial_value,
            rtol,
            atol,
            max_iter,
            omega,
            length_scale_rad,
            blend_alpha,
            blend_length_rad,
        )?;
        if let Some(res) = self.fill_uv_typed::<f64>(py, u, v, &lon_cow, &opts)? {
            return Ok(res);
        }
        if let Some(res) = self.fill_uv_typed::<f32>(py, u, v, &lon_cow, &opts)? {
            return Ok(res);
        }
        Err(PyTypeError::new_err(
            "SphericalPlan.fill_uv expects matching C-contiguous float32 or float64 writable NumPy arrays",
        ))
    }
}

/// Reusable precomputed reduced Gaussian grid-fill plan.
#[pyclass(frozen, module = "skybornspharm._spharm_rs.gridfill")]
struct ReducedPlan {
    inner: ReducedGridFillPlan,
    lon_rad: Option<Vec<f64>>,
    default_opts: GridFillOptions,
    default_global_mean: bool,
}

impl ReducedPlan {
    fn fill_typed<'py, T: GridFillFloat + Element>(
        &self,
        py: Python<'py>,
        grids: &Bound<'py, PyAny>,
        opts: &GridFillOptions,
        use_global_mean: bool,
    ) -> PyResult<Option<Py<PyAny>>> {
        let Ok(mut arr) = grids.extract::<PyReadwriteArrayDyn<'py, T>>() else {
            return Ok(None);
        };
        if !arr.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "ReducedPlan.fill expects C-contiguous float32 or float64 writable NumPy array",
            ));
        }
        let npoints = self.inner.npoints();
        let shape = arr.shape().to_vec();
        let (nt, is_batched) = split_leading_reduced(&shape, npoints, "ReducedPlan.fill")?;
        let g_slice = arr.as_slice_mut()?;
        let work = (nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work >= PAR_WORK_THRESHOLD, || {
            if use_global_mean {
                let mask = self.inner.mask();
                let mut out = Vec::with_capacity(nt);
                for g_k in g_slice[..nt * npoints].chunks_mut(npoints) {
                    let mean = slice_global_valid_mean(g_k, Some(mask));
                    let mut s_opts = *opts;
                    s_opts.init_mode = InitMode::Constant(mean);
                    out.push(self.inner.fill_slice(g_k, &s_opts)?);
                }
                Ok(out)
            } else {
                self.inner.fill_batch(g_slice, nt, opts)
            }
        })
        .map_err(PyValueError::new_err)?;
        Ok(Some(infos_to_py(py, infos, is_batched)?))
    }

    fn fill_uv_typed<'py, T: GridFillFloat + Element>(
        &self,
        py: Python<'py>,
        u: &Bound<'py, PyAny>,
        v: &Bound<'py, PyAny>,
        lon: Option<&[f64]>,
        opts: &GridFillOptions,
    ) -> PyResult<Option<Py<PyAny>>> {
        let (Ok(mut u_arr), Ok(mut v_arr)) = (
            u.extract::<PyReadwriteArrayDyn<'py, T>>(),
            v.extract::<PyReadwriteArrayDyn<'py, T>>(),
        ) else {
            return Ok(None);
        };
        if !u_arr.is_c_contiguous() || !v_arr.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "ReducedPlan.fill_uv expects C-contiguous float32 or float64 writable NumPy arrays",
            ));
        }
        let npoints = self.inner.npoints();
        let shape = u_arr.shape().to_vec();
        if v_arr.shape() != shape.as_slice() {
            return Err(PyValueError::new_err("u and v shapes must match"));
        }
        let (nt, is_batched) = split_leading_reduced(&shape, npoints, "ReducedPlan.fill_uv")?;
        let u_slice = u_arr.as_slice_mut()?;
        let v_slice = v_arr.as_slice_mut()?;
        let work = (3 * nt * npoints).saturating_mul(iter_estimate(opts.max_iter));
        let infos = maybe_detach(py, work >= PAR_WORK_THRESHOLD, || {
            self.inner.fill_uv_batch(u_slice, v_slice, lon, nt, opts)
        })
        .map_err(PyValueError::new_err)?;
        Ok(Some(infos_to_py(py, infos, is_batched)?))
    }
}

#[pymethods]
impl ReducedPlan {
    #[new]
    #[pyo3(signature = (
        mask,
        pl,
        colat_rad,
        lon_rad=None,
        method="harmonic",
        init_mode="zonal_mean",
        initial_value=0.0,
        rtol=None,
        atol=None,
        max_iter=None,
        omega=None,
        length_scale_rad=None,
        blend_alpha=0.5,
        blend_length_rad=0.05
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        mask: &Bound<'_, PyAny>,
        pl: &Bound<'_, PyAny>,
        colat_rad: PyReadonlyArray1<'_, f64>,
        lon_rad: Option<PyReadonlyArray1<'_, f64>>,
        method: &str,
        init_mode: &str,
        initial_value: f64,
        rtol: Option<&Bound<'_, PyAny>>,
        atol: Option<f64>,
        max_iter: Option<&Bound<'_, PyAny>>,
        omega: Option<f64>,
        length_scale_rad: Option<f64>,
        blend_alpha: f64,
        blend_length_rad: f64,
    ) -> PyResult<Self> {
        let pl_vec = parse_pl(pl)?;
        let npoints: usize = pl_vec.iter().sum();
        let shape = mask
            .getattr("shape")
            .and_then(|s| s.extract::<Vec<usize>>())
            .map_err(|_| PyTypeError::new_err("mask must be a 1D numpy array"))?;
        if shape.len() != 1 || shape[0] != npoints {
            return Err(PyValueError::new_err(format!(
                "mask for ReducedPlan must be 1D of length {npoints}, got {:?}",
                shape
            )));
        }
        let colat = borrow_1d_f64(&colat_rad)?;
        let mask_holder = extract_mask_slice(mask, None, &shape, "mask")?;
        let mask_sl = mask_holder.as_slice()?;
        let lons = match lon_rad {
            Some(ref lr) => {
                let s = borrow_1d_f64(lr)?;
                if s.len() != npoints {
                    return Err(PyValueError::new_err(format!(
                        "lon_rad length {} does not match sum(pl) {npoints}",
                        s.len()
                    )));
                }
                Some(s.into_owned())
            }
            None => None,
        };
        let (default_opts, default_global_mean) = build_options(
            method,
            init_mode,
            initial_value,
            rtol,
            atol,
            max_iter,
            omega,
            length_scale_rad,
            blend_alpha,
            blend_length_rad,
        )?;
        let inner = ReducedGridFillPlan::new(&pl_vec, &colat, mask_sl)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            lon_rad: lons,
            default_opts,
            default_global_mean,
        })
    }

    #[getter]
    fn nlat(&self) -> usize {
        self.inner.nlat()
    }

    #[getter]
    fn npoints(&self) -> usize {
        self.inner.npoints()
    }

    #[getter]
    fn gap_radius(&self) -> u32 {
        self.inner.gap_radius()
    }

    #[getter]
    fn n_missing(&self) -> usize {
        self.inner.n_missing()
    }

    #[pyo3(signature = (
        grids,
        method=None,
        init_mode=None,
        initial_value=None,
        rtol=None,
        atol=None,
        max_iter=None,
        omega=None,
        length_scale_rad=None,
        blend_alpha=None,
        blend_length_rad=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fill<'py>(
        &self,
        py: Python<'py>,
        grids: &Bound<'py, PyAny>,
        method: Option<&str>,
        init_mode: Option<&str>,
        initial_value: Option<f64>,
        rtol: Option<&Bound<'py, PyAny>>,
        atol: Option<f64>,
        max_iter: Option<&Bound<'py, PyAny>>,
        omega: Option<f64>,
        length_scale_rad: Option<f64>,
        blend_alpha: Option<f64>,
        blend_length_rad: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let (opts, use_global_mean) = resolve_plan_override(
            self.default_opts,
            self.default_global_mean,
            method,
            init_mode,
            initial_value,
            rtol,
            atol,
            max_iter,
            omega,
            length_scale_rad,
            blend_alpha,
            blend_length_rad,
        )?;
        if let Some(res) = self.fill_typed::<f64>(py, grids, &opts, use_global_mean)? {
            return Ok(res);
        }
        if let Some(res) = self.fill_typed::<f32>(py, grids, &opts, use_global_mean)? {
            return Ok(res);
        }
        Err(PyTypeError::new_err(
            "ReducedPlan.fill expects C-contiguous float32 or float64 writable NumPy array",
        ))
    }

    #[pyo3(signature = (
        u,
        v,
        lon_rad=None,
        method=None,
        init_mode=None,
        initial_value=None,
        rtol=None,
        atol=None,
        max_iter=None,
        omega=None,
        length_scale_rad=None,
        blend_alpha=None,
        blend_length_rad=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fill_uv<'py>(
        &self,
        py: Python<'py>,
        u: &Bound<'py, PyAny>,
        v: &Bound<'py, PyAny>,
        lon_rad: Option<PyReadonlyArray1<'py, f64>>,
        method: Option<&str>,
        init_mode: Option<&str>,
        initial_value: Option<f64>,
        rtol: Option<&Bound<'py, PyAny>>,
        atol: Option<f64>,
        max_iter: Option<&Bound<'py, PyAny>>,
        omega: Option<f64>,
        length_scale_rad: Option<f64>,
        blend_alpha: Option<f64>,
        blend_length_rad: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let lon_cow: Option<Cow<'_, [f64]>> = match lon_rad {
            Some(ref lr) => Some(borrow_1d_f64(lr)?),
            None => self.lon_rad.as_deref().map(Cow::Borrowed),
        };
        let (opts, _use_global_mean) = resolve_plan_override(
            self.default_opts,
            self.default_global_mean,
            method,
            init_mode,
            initial_value,
            rtol,
            atol,
            max_iter,
            omega,
            length_scale_rad,
            blend_alpha,
            blend_length_rad,
        )?;
        if let Some(res) = self.fill_uv_typed::<f64>(py, u, v, lon_cow.as_deref(), &opts)? {
            return Ok(res);
        }
        if let Some(res) = self.fill_uv_typed::<f32>(py, u, v, lon_cow.as_deref(), &opts)? {
            return Ok(res);
        }
        Err(PyTypeError::new_err(
            "ReducedPlan.fill_uv expects matching C-contiguous float32 or float64 writable NumPy arrays",
        ))
    }
}

/// Register the `_spharm_rs.gridfill` submodule and add it to `sys.modules`.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = parent.py();
    let m = PyModule::new(py, "gridfill")?;
    m.add_function(wrap_pyfunction!(fill_regular, &m)?)?;
    m.add_function(wrap_pyfunction!(fill_regular_uv, &m)?)?;
    m.add_function(wrap_pyfunction!(fill_reduced, &m)?)?;
    m.add_function(wrap_pyfunction!(fill_reduced_uv, &m)?)?;
    m.add_function(wrap_pyfunction!(fill_poisson, &m)?)?;
    m.add_class::<SphericalPlan>()?;
    m.add_class::<ReducedPlan>()?;
    parent.add_submodule(&m)?;
    let sys_modules = py.import("sys")?.getattr("modules")?;
    sys_modules.set_item("skybornspharm._spharm_rs.gridfill", &m)?;
    Ok(())
}
