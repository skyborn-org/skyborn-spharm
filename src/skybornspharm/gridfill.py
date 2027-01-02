"""Spherical and reduced-Gaussian gap-filling solvers (`gridfill`).

Provides standalone functions (``gridfill``, ``gridfill_vector``), reusable
fixed-mask plans (``GridFillPlan``), and convergence metadata
(``GridFillInfo``) across all four global grid geometries supported by
``skybornspharm``:

- Pole-inclusive uniform regular grids (SPHEREPACK-compatible)
- Pole-free or non-uniform regular grids (e.g. CMIP6 / OISST ``-89.5..89.5`` via ``lat=``)
- Full Gaussian grids
- Packed reduced Gaussian grids (via ``pl=``)
"""

from __future__ import annotations

import importlib
import math
import weakref
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _spharm_rs
from .spherical_harmonics import (
    DEFAULT_EARTH_RADIUS,
    MIN_NLAT,
    MIN_NLON,
    FloatArray,
    IntArray,
    LatOrderMode,
    LayoutMode,
    PrecisionMode,
    SpherepackError,
    ValidationError,
    _call_backend,
    _resolve_lat_order,
    _resolve_public_real_dtype,
    _validate_lat_order,
    _validate_layout,
    _validate_precision,
    gaussian_lats_wts,
    getspecindx,
)
from .spherical_harmonics import set_workers as _set_workers

__all__ = [
    "GridFillInfo",
    "GridFillPlan",
    "gridfill",
    "gridfill_vector",
]

FillMethod = Literal["auto", "harmonic", "biharmonic", "blend", "screened", "spectral", "poisson"]
InitMode = Literal["zonal_mean", "global_mean", "zonal_linear", "zero", "value", "constant"]
VectorMode = Literal["auto", "cartesian", "spectral", "component"]

_PDE_METHODS = ("harmonic", "biharmonic", "blend", "screened")
_CONCRETE_METHODS = _PDE_METHODS + ("spectral", "poisson")
_ALL_METHODS = ("auto",) + _CONCRETE_METHODS
_INIT_MODES = ("zonal_mean", "global_mean", "zonal_linear", "zero", "value", "constant")
_VECTOR_MODES = ("auto", "cartesian", "spectral", "component")
_DEFAULT_SCREENED_LENGTH_SCALE = 2000e3  # 2000 km in meters


@dataclass(frozen=True)
class GridFillInfo:
    """Convergence and geometry metadata produced by ``gridfill`` / ``gridfill_vector``."""

    converged: bool
    n_iter: int
    rel_residual: float
    abs_residual: float
    est_error: float
    gap_radius: int
    omega_used: float
    n_missing: int
    method: str


@dataclass(frozen=True)
class _GridGeometry:
    """Validated horizontal grid specification for scalar/vector gap filling."""

    gridtype: str  # "regular", "gaussian", or "reduced_gaussian"
    nlat: int
    nlon: int | None
    npoints: int
    pl: NDArray[np.int32] | None
    pl_data: NDArray[np.int32] | None
    colat_rad: NDArray[np.float64]
    lon_rad: NDArray[np.float64] | None
    south_to_north: bool
    is_reduced: bool
    is_uniform_pole_regular: bool
    is_gaussian_exact: bool


def _gridfill_backend():
    """Return the `skybornbackend.gridfill._gridfill` module from `skyborn-backend>=0.2.0`."""
    try:
        from skybornbackend.gridfill import _gridfill as mod
    except ImportError as exc:
        raise SpherepackError(
            "skyborn-backend>=0.2.0 is required for PDE and Poisson gridfill; "
            "install or upgrade skyborn-backend"
        ) from exc
    if not (hasattr(mod, "spherical_poisson_fill") and hasattr(mod, "SphericalPlan")):
        raise SpherepackError(
            "skyborn-backend>=0.2.0 is required for gridfill delegation; upgrade skyborn-backend to >=0.2.0"
        )
    return mod


_BACKEND_GLOBAL_MEAN_SUPPORT: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()


def _backend_supports_global_mean(gf_be: Any) -> bool:
    """Return True when ``gf_be`` natively supports ``init_mode='global_mean'``."""
    try:
        cached = _BACKEND_GLOBAL_MEAN_SUPPORT.get(gf_be)
    except TypeError:
        cached = None
    if cached is not None:
        return cached

    probe_grid = np.zeros((1, 3, 3), dtype=np.float64)
    probe_mask = np.zeros((3, 3), dtype=np.int32)
    try:
        gf_be.poisson_fill_corder(
            probe_grid,
            masks=probe_mask,
            relaxc=0.6,
            tolerance=1e-4,
            itermax=1,
            cyclic=True,
            init_mode="global_mean",
            initial_value=0.0,
        )
        supported = True
    except ValueError:
        supported = False

    try:
        _BACKEND_GLOBAL_MEAN_SUPPORT[gf_be] = supported
    except TypeError:
        pass
    return supported


def _map_backend_init_mode(init_mode: str, *, supports_global_mean: bool = False) -> str:
    """Map public `init` modes onto `skybornbackend` `init_mode` values."""
    if init_mode == "value":
        return "constant"
    if init_mode == "global_mean":
        return "global_mean" if supports_global_mean else "zonal_mean"
    return init_mode


def _slice_global_valid_mean(grid_slice: np.ndarray, mask_slice: np.ndarray) -> float:
    """Compute the finite valid mean for a single slice in float64."""
    valid = ~mask_slice
    if not np.any(valid):
        return 0.0
    vals = grid_slice[valid]
    finite_vals = vals[np.isfinite(vals)]
    if finite_vals.size == 0:
        return 0.0
    return float(np.mean(finite_vals, dtype=np.float64))


def _validate_method(method: str) -> str:
    if not isinstance(method, str):
        raise ValidationError(f"method must be a string, got {type(method).__name__}")
    norm = method.lower()
    if norm not in _ALL_METHODS:
        raise ValidationError(f'method must be one of {_ALL_METHODS}, got "{method}"')
    return norm


def _validate_init_mode(init: str, initial_value: float) -> tuple[str, float]:
    if not isinstance(init, str):
        raise ValidationError(f"init must be a string, got {type(init).__name__}")
    norm = init.lower()
    if norm not in _INIT_MODES:
        raise ValidationError(f'init must be one of {_INIT_MODES}, got "{init}"')
    try:
        init_val = float(initial_value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"initial_value must be finite float, got {initial_value!r}") from exc
    if not math.isfinite(init_val):
        raise ValidationError(f"initial_value must be finite, got {initial_value}")
    if norm == "zero":
        return "value", 0.0
    if norm == "constant":
        return "value", init_val
    return norm, init_val


def _validate_vector_mode(vector_mode: str) -> str:
    if not isinstance(vector_mode, str):
        raise ValidationError(f"vector_mode must be a string, got {type(vector_mode).__name__}")
    norm = vector_mode.lower()
    if norm not in _VECTOR_MODES:
        raise ValidationError(f'vector_mode must be one of {_VECTOR_MODES}, got "{vector_mode}"')
    return norm


def _validate_rsphere(rsphere: float) -> float:
    try:
        val = float(rsphere)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"rsphere must be a positive number, got {rsphere!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValidationError(f"rsphere must be positive, got {rsphere}")
    return val


def _validate_tol(tol: str | float, method: str) -> float:
    if isinstance(tol, str):
        if tol.lower() != "auto":
            raise ValidationError(f'tol must be "auto" or a positive float, got {tol!r}')
        if method == "poisson":
            return 1e-4
        if method == "spectral":
            return 1e-6
        return 1e-5
    if isinstance(tol, bool):
        raise ValidationError(f'tol must be "auto" or a positive float, got {tol!r}')
    try:
        val = float(tol)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f'tol must be "auto" or a positive float, got {tol!r}') from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValidationError(f"tol must be positive and finite, got {tol}")
    return val


def _validate_max_iter(max_iter: str | int, method: str) -> int | None:
    if isinstance(max_iter, str):
        if max_iter.lower() != "auto":
            raise ValidationError(f'max_iter must be "auto" or a positive integer, got {max_iter!r}')
        if method == "poisson":
            return 500
        return None
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)):
        raise ValidationError(f'max_iter must be "auto" or a positive integer, got {max_iter!r}')
    val = int(max_iter)
    if val < 1:
        raise ValidationError(f"max_iter must be >= 1, got {max_iter}")
    return val


def _validate_relax(relax: float | None, method: str) -> float | None:
    if relax is None:
        return 0.6 if method == "poisson" else None
    if isinstance(relax, bool):
        raise ValidationError(f"relax must be a float in (0, 2), got {relax!r}")
    try:
        val = float(relax)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"relax must be a float in (0, 2), got {relax!r}") from exc
    if not math.isfinite(val) or not (0.0 < val < 2.0):
        raise ValidationError(f"relax must be strictly in (0, 2), got {relax}")
    return val


def _validate_pde_params(
    method: str,
    rsphere: float,
    length_scale: float | None,
    blend_alpha: float,
    blend_length: float,
    spectral_reg: float,
) -> tuple[float | None, float, float, float]:
    length_scale_rad: float | None = None
    if length_scale is not None:
        if isinstance(length_scale, bool):
            raise ValidationError("length_scale must be a positive float")
        ls = float(length_scale)
        if not math.isfinite(ls) or ls <= 0.0:
            raise ValidationError(f"length_scale must be positive, got {length_scale}")
        length_scale_rad = ls / rsphere
    elif method == "screened":
        length_scale_rad = _DEFAULT_SCREENED_LENGTH_SCALE / rsphere

    ba = float(blend_alpha)
    if not math.isfinite(ba) or not (0.0 <= ba <= 1.0):
        raise ValidationError(f"blend_alpha must be in [0, 1], got {blend_alpha}")

    bl = float(blend_length)
    if not math.isfinite(bl) or bl <= 0.0:
        raise ValidationError(f"blend_length must be positive, got {blend_length}")

    sr = float(spectral_reg)
    if not math.isfinite(sr) or sr < 0.0:
        raise ValidationError(f"spectral_reg must be >= 0, got {spectral_reg}")

    return length_scale_rad, ba, bl, sr


def _validate_pl(pl: ArrayLike) -> NDArray[np.int32]:
    arr = np.asarray(pl)
    if arr.ndim != 1:
        raise ValidationError(f"pl must be rank 1, got shape {arr.shape}")
    if arr.size < MIN_NLAT:
        raise ValidationError(f"pl must contain at least {MIN_NLAT} rows, got {arr.size}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValidationError(f"pl must have an integer dtype, got {arr.dtype}")
    arr_i32 = np.ascontiguousarray(arr, dtype=np.int32)
    if np.any(arr_i32 < MIN_NLON):
        raise ValidationError(f"each reduced Gaussian row must contain >= {MIN_NLON} points")
    return arr_i32


def _resolve_grid_geometry(
    *,
    gridtype: str,
    nlat: int,
    nlon: int | None,
    lat: FloatArray | None,
    pl: IntArray | None,
    lat_order: str,
) -> _GridGeometry:
    """Validate grid parameters and construct colatitude/longitude coordinates."""
    if not isinstance(gridtype, str):
        raise ValidationError(f"gridtype must be a string, got {type(gridtype).__name__}")
    gt = gridtype.lower()

    if pl is not None:
        if gt not in ("regular", "gaussian", "reduced_gaussian", "reduced"):
            raise ValidationError(
                f'gridtype must be "reduced_gaussian", "gaussian", or "regular" '
                f'when pl is provided, got "{gridtype}"'
            )
        pl_arr = _validate_pl(pl)
        if pl_arr.size != nlat:
            raise ValidationError(f"len(pl) ({pl_arr.size}) does not match nlat ({nlat})")
        npoints = int(pl_arr.sum())
        _, s2n = _resolve_lat_order(nlat, lat_order, lat)
        gauss_n2s, _ = gaussian_lats_wts(nlat)
        if lat is None:
            lat_deg = gauss_n2s[::-1].copy() if s2n else gauss_n2s
            is_gauss = True
        else:
            lat_deg = np.asarray(lat, dtype=np.float64)
            if np.any(lat_deg < -90.0) or np.any(lat_deg > 90.0):
                raise ValidationError("lat values must lie within [-90, 90] degrees")
            expected = gauss_n2s[::-1] if s2n else gauss_n2s
            is_gauss = bool(np.allclose(lat_deg, expected, atol=1e-5, rtol=0.0))

        colat_rad = np.ascontiguousarray(np.deg2rad(90.0 - lat_deg), dtype=np.float64)
        pl_data = np.ascontiguousarray(pl_arr[::-1] if s2n else pl_arr, dtype=np.int32)
        return _GridGeometry(
            gridtype="reduced_gaussian",
            nlat=nlat,
            nlon=None,
            npoints=npoints,
            pl=pl_arr,
            pl_data=pl_data,
            colat_rad=colat_rad,
            lon_rad=None,
            south_to_north=s2n,
            is_reduced=True,
            is_uniform_pole_regular=False,
            is_gaussian_exact=is_gauss,
        )

    if gt in ("reduced_gaussian", "reduced"):
        raise ValidationError("pl must be provided for reduced_gaussian grids")
    if gt not in ("regular", "gaussian"):
        raise ValidationError(
            f'gridtype must be "regular", "gaussian", or "reduced_gaussian", got "{gridtype}"'
        )
    if nlat < MIN_NLAT:
        raise ValidationError(f"nlat must be >= {MIN_NLAT}, got {nlat}")
    if nlon is None or nlon < MIN_NLON:
        raise ValidationError(f"nlon must be >= {MIN_NLON}, got {nlon}")

    _, s2n = _resolve_lat_order(nlat, lat_order, lat)

    if gt == "regular":
        expected = (
            np.linspace(-90.0, 90.0, nlat, dtype=np.float64)
            if s2n
            else np.linspace(90.0, -90.0, nlat, dtype=np.float64)
        )
        if lat is None:
            lat_deg = expected
            is_uniform_pole = True
        else:
            lat_deg = np.asarray(lat, dtype=np.float64)
            if np.any(lat_deg < -90.0) or np.any(lat_deg > 90.0):
                raise ValidationError("lat values must lie within [-90, 90] degrees")
            is_uniform_pole = bool(np.allclose(lat_deg, expected, atol=1e-5, rtol=0.0))
        is_gauss = False
    else:
        gauss_n2s, _ = gaussian_lats_wts(nlat)
        expected = gauss_n2s[::-1].copy() if s2n else gauss_n2s
        if lat is None:
            lat_deg = expected
            is_gauss = True
        else:
            lat_deg = np.asarray(lat, dtype=np.float64)
            if np.any(lat_deg < -90.0) or np.any(lat_deg > 90.0):
                raise ValidationError("lat values must lie within [-90, 90] degrees")
            is_gauss = bool(np.allclose(lat_deg, expected, atol=1e-5, rtol=0.0))
        is_uniform_pole = False

    colat_rad = np.ascontiguousarray(np.deg2rad(90.0 - lat_deg), dtype=np.float64)
    lon_rad = np.ascontiguousarray(
        np.linspace(0.0, 2.0 * math.pi, nlon, endpoint=False, dtype=np.float64),
        dtype=np.float64,
    )
    return _GridGeometry(
        gridtype=gt,
        nlat=nlat,
        nlon=nlon,
        npoints=nlat * nlon,
        pl=None,
        pl_data=None,
        colat_rad=colat_rad,
        lon_rad=lon_rad,
        south_to_north=s2n,
        is_reduced=False,
        is_uniform_pole_regular=is_uniform_pole,
        is_gaussian_exact=is_gauss,
    )


def _validate_method_geometry(
    method: str, vector_mode: str, geom: _GridGeometry, ntrunc: int | None
) -> int | None:
    """Validate compatibility between fill method, vector_mode, and grid geometry."""
    if method == "poisson" and geom.is_reduced:
        raise ValidationError(
            'method="poisson" is only supported on 2D rectangular grids, not reduced Gaussian (pl) grids'
        )
    if method == "spectral" or vector_mode == "spectral":
        if geom.gridtype == "regular" and not geom.is_uniform_pole_regular:
            raise ValidationError(
                'method="spectral" requires a pole-inclusive uniform regular grid; '
                'use "harmonic", "biharmonic", "blend", or "screened" for pole-free or non-uniform grids'
            )
        if geom.gridtype in ("gaussian", "reduced_gaussian") and not geom.is_gaussian_exact:
            raise ValidationError('method="spectral" requires standard Gaussian latitudes')

    if ntrunc is None:
        return geom.nlat - 1 if method == "spectral" or vector_mode == "spectral" else None
    if isinstance(ntrunc, bool) or not isinstance(ntrunc, (int, np.integer)):
        raise ValidationError(f"ntrunc must be an integer, got {ntrunc!r}")
    nt_val = int(ntrunc)
    if nt_val < 0 or nt_val > geom.nlat - 1:
        raise ValidationError(f"ntrunc must be between 0 and {geom.nlat - 1}, got {nt_val}")
    return nt_val


def _infer_2d_layout_and_shape(
    arr: np.ndarray,
    layout: str,
    lat: FloatArray | None,
    mask_arr: np.ndarray | None,
    expected_spatial: tuple[int, int] | None,
    operation_name: str,
) -> tuple[str, int, int, tuple[int, ...]]:
    """Resolve ('c'|'legacy', nlat, nlon, batch_shape) for 2D/ND rectangular grid arrays."""
    if arr.ndim < 2:
        raise ValidationError(f"{operation_name} needs at least a rank 2 array, got rank {arr.ndim}")

    if expected_spatial is not None:
        exp_nlat, exp_nlon = expected_spatial
        if layout == "c":
            if arr.shape[-2:] != (exp_nlat, exp_nlon):
                raise ValidationError(
                    f"{operation_name} needs trailing grid shape ({exp_nlat}, {exp_nlon}), got {arr.shape}"
                )
            return "c", exp_nlat, exp_nlon, arr.shape[:-2]
        if layout == "legacy":
            if arr.shape[:2] != (exp_nlat, exp_nlon):
                raise ValidationError(
                    f"{operation_name} needs leading grid shape ({exp_nlat}, {exp_nlon}), got {arr.shape}"
                )
            return "legacy", exp_nlat, exp_nlon, arr.shape[2:]
        if arr.ndim == 2:
            if arr.shape != (exp_nlat, exp_nlon):
                raise ValidationError(
                    f"{operation_name} needs shape ({exp_nlat}, {exp_nlon}), got {arr.shape}"
                )
            return "c", exp_nlat, exp_nlon, ()
        is_c = arr.shape[-2:] == (exp_nlat, exp_nlon)
        is_legacy = arr.shape[:2] == (exp_nlat, exp_nlon)
        if is_c and not is_legacy:
            return "c", exp_nlat, exp_nlon, arr.shape[:-2]
        if is_legacy and not is_c:
            return "legacy", exp_nlat, exp_nlon, arr.shape[2:]
        if is_c and is_legacy:
            if arr.flags.f_contiguous and not arr.flags.c_contiguous:
                return "legacy", exp_nlat, exp_nlon, arr.shape[2:]
            return "c", exp_nlat, exp_nlon, arr.shape[:-2]
        raise ValidationError(f"{operation_name} needs grid shape ({exp_nlat}, {exp_nlon}), got {arr.shape}")

    if layout == "c":
        return "c", arr.shape[-2], arr.shape[-1], arr.shape[:-2]
    if layout == "legacy":
        return "legacy", arr.shape[0], arr.shape[1], arr.shape[2:]

    # layout == "auto" without fixed expected_spatial
    if arr.ndim == 2:
        return "c", arr.shape[0], arr.shape[1], ()

    if mask_arr is not None and mask_arr.ndim == 2:
        ms = mask_arr.shape
        is_c = arr.shape[-2:] == ms
        is_legacy = arr.shape[:2] == ms
        if is_c and not is_legacy:
            return "c", ms[0], ms[1], arr.shape[:-2]
        if is_legacy and not is_c:
            return "legacy", ms[0], ms[1], arr.shape[2:]

    if lat is not None:
        lat_len = int(np.asarray(lat).size)
        is_c = arr.shape[-2] == lat_len
        is_legacy = arr.shape[0] == lat_len
        if is_c and not is_legacy:
            return "c", arr.shape[-2], arr.shape[-1], arr.shape[:-2]
        if is_legacy and not is_c:
            return "legacy", arr.shape[0], arr.shape[1], arr.shape[2:]

    if arr.flags.f_contiguous and not arr.flags.c_contiguous:
        return "legacy", arr.shape[0], arr.shape[1], arr.shape[2:]
    return "c", arr.shape[-2], arr.shape[-1], arr.shape[:-2]


def _infer_reduced_layout_and_shape(
    arr: np.ndarray, layout: str, npoints: int, operation_name: str
) -> tuple[str, tuple[int, ...]]:
    """Resolve ('c'|'legacy', batch_shape) for packed reduced Gaussian arrays."""
    if arr.ndim < 1:
        raise ValidationError(f"{operation_name} needs at least a rank 1 packed array, got rank {arr.ndim}")
    if arr.ndim == 1:
        if arr.shape[0] != npoints:
            raise ValidationError(f"{operation_name} needs packed size {npoints}, got {arr.shape[0]}")
        return "c", ()
    if layout == "c":
        if arr.shape[-1] != npoints:
            raise ValidationError(f"{operation_name} needs trailing dimension {npoints}, got {arr.shape}")
        return "c", arr.shape[:-1]
    if layout == "legacy":
        if arr.shape[0] != npoints:
            raise ValidationError(f"{operation_name} needs leading dimension {npoints}, got {arr.shape}")
        return "legacy", arr.shape[1:]

    is_c = arr.shape[-1] == npoints
    is_legacy = arr.shape[0] == npoints
    if is_c and not is_legacy:
        return "c", arr.shape[:-1]
    if is_legacy and not is_c:
        return "legacy", arr.shape[1:]
    if is_c and is_legacy:
        if arr.flags.f_contiguous and not arr.flags.c_contiguous:
            return "legacy", arr.shape[1:]
        return "c", arr.shape[:-1]
    raise ValidationError(f"{operation_name} needs packed dimension {npoints}, got shape {arr.shape}")


def _extract_raw_and_ma_mask(
    data: Any, inplace: bool, precision: str, name: str
) -> tuple[np.ndarray, np.ndarray | None, np.dtype]:
    """Extract underlying ndarray, optional MaskedArray mask, and output dtype."""
    is_ma = np.ma.isMaskedArray(data)
    if inplace:
        if not isinstance(data, np.ndarray):
            raise ValidationError(f"inplace=True requires a numpy.ndarray for {name}")
        raw = cast(np.ndarray, data.data) if is_ma else data
        if not raw.flags.writeable:
            raise ValidationError(f"inplace=True requires a writeable array for {name}")
        if raw.dtype not in (np.float32, np.float64):
            raise ValidationError(
                f"inplace=True requires float32 or float64 dtype for {name}, got {raw.dtype}"
            )
        out_dtype = _resolve_public_real_dtype(precision, raw)
        if out_dtype != raw.dtype:
            raise ValidationError(f"inplace=True with {raw.dtype} conflicts with precision={precision!r}")
    else:
        raw = (
            cast(np.ndarray, data.data) if is_ma else (data if type(data) is np.ndarray else np.asarray(data))
        )
        out_dtype = _resolve_public_real_dtype(precision, raw)

    ma_mask = np.ma.getmaskarray(data) if (is_ma and np.ma.is_masked(data)) else None
    return raw, ma_mask, out_dtype


def _to_c_batch(
    arr: np.ndarray,
    resolved_layout: str,
    spatial_shape: tuple[int, ...],
    batch_shape: tuple[int, ...],
    dtype: np.dtype,
    copy_if_alias: bool,
) -> np.ndarray:
    """Normalize array to C-contiguous (nt, *spatial_shape) of the given dtype."""
    nt = 1 if not batch_shape else math.prod(batch_shape)
    ndim_spatial = len(spatial_shape)
    if arr.ndim == ndim_spatial:
        reshaped = arr.reshape((1,) + spatial_shape)
    elif resolved_layout == "c":
        reshaped = arr.reshape((nt,) + spatial_shape)
    else:
        reshaped = np.moveaxis(arr.reshape(spatial_shape + (nt,)), -1, 0)

    if reshaped.dtype == dtype and reshaped.flags.c_contiguous:
        return reshaped.copy() if copy_if_alias else reshaped
    return np.ascontiguousarray(reshaped, dtype=dtype)


def _restore_from_c_batch(
    c_batch: np.ndarray,
    resolved_layout: str,
    spatial_shape: tuple[int, ...],
    batch_shape: tuple[int, ...],
    out_dtype: np.dtype,
) -> np.ndarray:
    """Restore (nt, *spatial_shape) back to caller's shape, layout, and dtype."""
    arr = c_batch if c_batch.dtype == out_dtype else c_batch.astype(out_dtype, copy=False)
    if not batch_shape:
        return arr[0]
    if resolved_layout == "c":
        return arr.reshape(batch_shape + spatial_shape)
    return np.moveaxis(arr, 0, -1).reshape(spatial_shape + batch_shape)


def _write_back_inplace(
    target: np.ndarray,
    filled_c: np.ndarray,
    resolved_layout: str,
    spatial_shape: tuple[int, ...],
    batch_shape: tuple[int, ...],
) -> None:
    """Write filled result back into caller's original array when not already aliased."""
    if np.shares_memory(target, filled_c) and target.dtype == filled_c.dtype:
        return
    restored = _restore_from_c_batch(filled_c, resolved_layout, spatial_shape, batch_shape, target.dtype)
    np.copyto(target, restored)


def _normalize_mask_array(
    mask: ArrayLike | None,
    ma_mask: np.ndarray | None,
    work_c: np.ndarray,
    resolved_layout: str,
    spatial_shape: tuple[int, ...],
    batch_shape: tuple[int, ...],
    orig_shape: tuple[int, ...],
    name: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build C-contiguous bool mask (nt, *spatial_shape) and optional shared 2D/1D mask."""
    nt = work_c.shape[0]
    nonfinite = ~np.isfinite(work_c)

    explicit_spatial: np.ndarray | None = None
    explicit_full: np.ndarray | None = None

    def _ingest_mask_source(src: ArrayLike, label: str) -> None:
        nonlocal explicit_spatial, explicit_full
        m_arr = np.asarray(src, dtype=bool)
        if m_arr.shape == spatial_shape:
            m_c = np.ascontiguousarray(m_arr)
            explicit_spatial = m_c if explicit_spatial is None else (explicit_spatial | m_c)
        elif m_arr.shape == orig_shape:
            m_c = _to_c_batch(
                m_arr,
                resolved_layout,
                spatial_shape,
                batch_shape,
                np.dtype(bool),
                copy_if_alias=False,
            )
            explicit_full = m_c if explicit_full is None else (explicit_full | m_c)
        else:
            raise ValidationError(
                f"{label} must have shape {spatial_shape} or {orig_shape}, got {m_arr.shape}"
            )

    if mask is not None:
        _ingest_mask_source(mask, name)
    if ma_mask is not None:
        _ingest_mask_source(ma_mask, f"{name} (MaskedArray)")

    if explicit_full is not None:
        combined = explicit_full | nonfinite
        if explicit_spatial is not None:
            combined |= explicit_spatial[None, ...]
    elif explicit_spatial is not None:
        combined = np.broadcast_to(explicit_spatial[None, ...], work_c.shape) | nonfinite
    else:
        combined = nonfinite

    combined = np.ascontiguousarray(combined, dtype=bool)
    if nt == 0:
        shared = explicit_spatial if explicit_spatial is not None else np.zeros(spatial_shape, dtype=bool)
        return combined, shared

    if nt == 1:
        return combined, np.ascontiguousarray(combined[0], dtype=bool)

    first = combined[0]
    if np.all(combined == first[None, ...]):
        return combined, np.ascontiguousarray(first, dtype=bool)
    return combined, None


def _compute_gap_radius_fallback(
    mask_slice: np.ndarray,
    is_reduced: bool,
    *,
    max_radius: int | None = None,
) -> int:
    """Compute 2D 4-connected zonal-cyclic gap radius, with optional early-exit bound."""
    if not np.any(mask_slice):
        return 0
    if np.all(mask_slice):
        return int(max(mask_slice.shape))
    if is_reduced:
        return 1
    if max_radius is not None and max_radius <= 0:
        return max_radius + 1

    if max_radius is None:
        try:
            ndimage = importlib.import_module("scipy.ndimage")
        except ImportError:
            pass
        else:
            nlon = mask_slice.shape[1]
            if nlon > 1:
                pad = nlon // 2
                padded = np.concatenate([mask_slice[:, -pad:], mask_slice, mask_slice[:, :pad]], axis=1)
                dt = ndimage.distance_transform_cdt(padded, metric="taxicab")
                return int(np.max(dt[:, pad : pad + nlon]))
            dt = ndimage.distance_transform_cdt(mask_slice, metric="taxicab")
            return int(np.max(dt))

    # 2D 4-connected + zonal cyclic multi-source BFS via NumPy wave expansion
    valid = ~mask_slice
    frontier = mask_slice & (
        np.roll(valid, 1, axis=1)
        | np.roll(valid, -1, axis=1)
        | np.vstack([np.zeros((1, mask_slice.shape[1]), dtype=bool), valid[:-1]])
        | np.vstack([valid[1:], np.zeros((1, mask_slice.shape[1]), dtype=bool)])
    )
    cur_d = 1
    max_d = 0
    remaining = mask_slice.copy()
    while np.any(frontier):
        max_d = cur_d
        remaining &= ~frontier
        if not np.any(remaining):
            break
        if max_radius is not None and cur_d >= max_radius:
            return max_radius + 1
        frontier = remaining & (
            np.roll(frontier, 1, axis=1)
            | np.roll(frontier, -1, axis=1)
            | np.vstack([np.zeros((1, mask_slice.shape[1]), dtype=bool), frontier[:-1]])
            | np.vstack([frontier[1:], np.zeros((1, mask_slice.shape[1]), dtype=bool)])
        )
        cur_d += 1
    return max_d


def _estimate_reduced_gap_radius(mask_1d: np.ndarray, pl: np.ndarray) -> int:
    """Estimate effective gap radius on a packed reduced-Gaussian mask."""
    if not np.any(mask_1d):
        return 0
    if np.all(mask_1d):
        return int(len(pl))

    max_zonal_run = 0
    max_lat_run = 0
    cur_lat_run = 0
    offset = 0
    for row_len_raw in pl:
        row_len = int(row_len_raw)
        row = mask_1d[offset : offset + row_len]
        offset += row_len
        if np.any(row):
            cur_lat_run += 1
            if cur_lat_run > max_lat_run:
                max_lat_run = cur_lat_run
            if np.all(row):
                if row_len > max_zonal_run:
                    max_zonal_run = row_len
            else:
                padded = np.concatenate(([False], row, [False]))
                diffs = np.diff(padded.astype(np.int8))
                starts = np.flatnonzero(diffs == 1)
                ends = np.flatnonzero(diffs == -1)
                lengths = ends - starts
                row_max = int(np.max(lengths))
                if row[0] and row[-1] and len(lengths) >= 2:
                    row_max = max(row_max, int(lengths[0] + lengths[-1]))
                if row_max > max_zonal_run:
                    max_zonal_run = row_max
        else:
            cur_lat_run = 0

    if max_zonal_run <= 2 and max_lat_run <= 2:
        return 1
    if max_zonal_run <= 4 and max_lat_run <= 4:
        return 2
    return max(3, min(max_zonal_run, max_lat_run) // 2 + 1)


def _resolve_auto_method(
    mask_c: np.ndarray | None,
    shared_mask: np.ndarray | None,
    geom: _GridGeometry,
    *,
    for_transform: bool = False,
    known_gap_radius: int | None = None,
) -> str:
    """Choose concrete PDE method ('harmonic' or 'blend') when `method='auto'`."""
    cutoff = 1 if for_transform else 2
    if known_gap_radius is not None:
        radius = int(known_gap_radius)
    else:
        rep_mask: np.ndarray | None = None
        if shared_mask is not None:
            if np.any(shared_mask):
                rep_mask = shared_mask
        elif mask_c is not None:
            for k in range(mask_c.shape[0]):
                if np.any(mask_c[k]):
                    rep_mask = mask_c[k]
                    break
        if rep_mask is None:
            return "harmonic"
        radius = (
            _estimate_reduced_gap_radius(rep_mask, geom.pl_data)
            if geom.is_reduced and geom.pl_data is not None
            else _compute_gap_radius_fallback(rep_mask, is_reduced=False, max_radius=cutoff)
        )
    return "harmonic" if radius <= cutoff else "blend"


def _aggregate_infos(infos: list[dict[str, Any]], method: str) -> GridFillInfo:
    """Aggregate per-slice backend metadata dictionaries into a single GridFillInfo."""
    if not infos:
        return GridFillInfo(
            converged=True,
            n_iter=0,
            rel_residual=0.0,
            abs_residual=0.0,
            est_error=0.0,
            gap_radius=0,
            omega_used=0.0,
            n_missing=0,
            method=method,
        )
    return GridFillInfo(
        converged=all(bool(d["converged"]) for d in infos),
        n_iter=max(int(d["n_iter"]) for d in infos),
        rel_residual=max(float(d["rel_residual"]) for d in infos),
        abs_residual=max(float(d["abs_residual"]) for d in infos),
        est_error=max(float(d["est_error"]) for d in infos),
        gap_radius=max(int(d["gap_radius"]) for d in infos),
        omega_used=float(infos[0].get("omega_used", 0.0)),
        n_missing=sum(int(d["n_missing"]) for d in infos),
        method=method,
    )


def _normalize_backend_infos(raw_info: Any, nt: int, method: str) -> GridFillInfo:
    """Normalize dict or list-of-dicts returned by Rust backend into GridFillInfo."""
    if isinstance(raw_info, GridFillInfo):
        return raw_info
    if isinstance(raw_info, dict):
        return _aggregate_infos([raw_info], method)
    if isinstance(raw_info, (list, tuple)):
        return _aggregate_infos(list(raw_info), method)
    raise SpherepackError(
        f"Unexpected metadata object from skybornbackend.gridfill: {type(raw_info).__name__}"
    )


def _create_sht_core(geom: _GridGeometry, rsphere: float) -> Any:
    """Instantiate RustSpharmCore or RustReducedSpharmCore for spectral filling."""
    if geom.is_reduced:
        return _call_backend(
            _spharm_rs.RustReducedSpharmCore,
            geom.pl,
            rsphere,
            "stored",
            operation_name="RustReducedSpharmCore initialization",
        )
    return _call_backend(
        _spharm_rs.RustSpharmCore,
        geom.nlon,
        geom.nlat,
        rsphere,
        geom.gridtype,
        "stored",
        operation_name="RustSpharmCore initialization",
    )


def _make_spectral_info_dict(
    *,
    converged: bool,
    n_iter: int,
    rel_residual: float,
    abs_residual: float,
    est_error: float,
    gap_radius: int,
    n_missing: int,
) -> dict[str, Any]:
    return {
        "converged": converged,
        "n_iter": n_iter,
        "rel_residual": rel_residual,
        "abs_residual": abs_residual,
        "est_error": est_error,
        "gap_radius": gap_radius,
        "omega_used": 0.0,
        "n_missing": n_missing,
    }


def _solve_preconditioned_cg(
    rhs: tuple[np.ndarray, ...],
    pinv: np.ndarray,
    apply_op: Callable[[tuple[np.ndarray, ...]], tuple[np.ndarray, ...]],
    dot: Callable[[tuple[np.ndarray, ...], tuple[np.ndarray, ...]], np.ndarray],
    rtol: float,
    max_iter: int,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run preconditioned CG over a tuple of spectral component batches."""
    x = tuple(np.zeros_like(b) for b in rhs)
    r = tuple(b.copy() for b in rhs)
    z = tuple(rk * pinv[None, :] for rk in r)
    p = tuple(zk.copy() for zk in z)

    rz_old = dot(r, z)
    b_norm = np.sqrt(np.maximum(dot(rhs, rhs), 0.0))

    n_grp = rhs[0].shape[0]
    converged = b_norm <= 1e-30
    dead = np.zeros(n_grp, dtype=bool)
    n_iters = np.zeros(n_grp, dtype=np.int64)
    rel_res = np.where(converged, 0.0, 1.0)
    abs_res = np.zeros(n_grp, dtype=np.float64)

    active_idx = np.flatnonzero(~converged)
    for it in range(1, max_iter + 1):
        if active_idx.size == 0:
            break
        p_act = tuple(pk[active_idx] for pk in p)
        ap_act = apply_op(p_act)

        denom = dot(p_act, ap_act)
        valid_step = denom > 1e-30
        if not np.all(valid_step):
            dead[active_idx[~valid_step]] = True
        if not np.any(valid_step):
            break
        step_idx = active_idx[valid_step]
        alpha = rz_old[step_idx] / denom[valid_step]
        for xk, rk, pk, apk in zip(x, r, p, ap_act):
            xk[step_idx] += alpha[:, None] * pk[step_idx]
            rk[step_idx] -= alpha[:, None] * apk[valid_step]

        r_step = tuple(rk[step_idx] for rk in r)
        r_norm = np.sqrt(np.maximum(dot(r_step, r_step), 0.0))
        rel_step = r_norm / b_norm[step_idx]
        n_iters[step_idx] = it
        rel_res[step_idx] = rel_step
        abs_res[step_idx] = r_norm

        done_now = rel_step <= rtol
        converged[step_idx[done_now]] = True

        cont_idx = step_idx[~done_now]
        if cont_idx.size > 0:
            r_cont = tuple(rk[cont_idx] for rk in r)
            z_cont = tuple(rk * pinv[None, :] for rk in r_cont)
            rz_new = dot(r_cont, z_cont)
            beta = np.where(rz_old[cont_idx] > 1e-30, rz_new / rz_old[cont_idx], 0.0)
            for pk, zk, zck in zip(p, z, z_cont):
                pk[cont_idx] = zck + beta[:, None] * pk[cont_idx]
                zk[cont_idx] = zck
            rz_old[cont_idx] = rz_new
        active_idx = np.flatnonzero(~converged & ~dead & (b_norm > 1e-30))

    return x, converged, n_iters, rel_res, abs_res


def _run_spectral_fill_groups(
    *,
    nt: int,
    mask_c: np.ndarray,
    shared_mask: np.ndarray | None,
    geom: _GridGeometry,
    return_info: bool,
    fill_all_missing: Callable[[np.ndarray], None],
    solve_non_trivial: Callable[
        [np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ],
) -> GridFillInfo:
    """Dispatch shared/per-slice masks, trivial-mask shortcuts, and info aggregation."""
    if nt == 0:
        return _aggregate_infos([], "spectral")

    plane_size = geom.npoints

    def _solve_group(indices: np.ndarray, mask_slice: np.ndarray) -> list[dict[str, Any]]:
        n_miss = int(np.count_nonzero(mask_slice))
        if n_miss == 0:
            return [
                _make_spectral_info_dict(
                    converged=True,
                    n_iter=0,
                    rel_residual=0.0,
                    abs_residual=0.0,
                    est_error=0.0,
                    gap_radius=0,
                    n_missing=0,
                )
                for _ in indices
            ]

        gap_rad = _compute_gap_radius_fallback(mask_slice, geom.is_reduced) if return_info else 0
        if n_miss == plane_size:
            fill_all_missing(indices)
            return [
                _make_spectral_info_dict(
                    converged=True,
                    n_iter=0,
                    rel_residual=0.0,
                    abs_residual=0.0,
                    est_error=0.0,
                    gap_radius=gap_rad,
                    n_missing=n_miss,
                )
                for _ in indices
            ]

        valid = ~mask_slice
        converged, n_iters, rel_res, abs_res, scale = solve_non_trivial(indices, valid)
        return [
            _make_spectral_info_dict(
                converged=bool(converged[local_i]),
                n_iter=int(n_iters[local_i]),
                rel_residual=float(rel_res[local_i]),
                abs_residual=float(abs_res[local_i]),
                est_error=float(rel_res[local_i] * scale[local_i]),
                gap_radius=gap_rad,
                n_missing=n_miss,
            )
            for local_i in range(len(indices))
        ]

    if shared_mask is not None:
        all_infos = _solve_group(np.arange(nt), shared_mask)
    else:
        all_infos = []
        for k in range(nt):
            all_infos.extend(_solve_group(np.array([k]), mask_c[k]))
    return _aggregate_infos(all_infos, "spectral")


def _spectral_fill_scalar_batch(
    work_c: np.ndarray,
    mask_c: np.ndarray,
    shared_mask: np.ndarray | None,
    geom: _GridGeometry,
    rsphere: float,
    core: Any,
    ntrunc: int,
    spectral_reg: float,
    rtol: float,
    max_iter: int,
    initial_value: float,
    return_info: bool,
) -> GridFillInfo:
    """Native skyborn-spharm scalar CG-Sobolev H^2 inpainting (in-place on work_c)."""
    nt = work_c.shape[0]
    if nt == 0:
        return _aggregate_infos([], "spectral")

    indxm, indxn = getspecindx(ntrunc)
    mw = np.where(indxm == 0, 1.0, 2.0)
    nn1 = (indxn * (indxn + 1)).astype(np.float64)
    reg_diag = spectral_reg * (nn1**2)
    s2n = geom.south_to_north

    def _dot(a: tuple[np.ndarray, ...], b: tuple[np.ndarray, ...]) -> np.ndarray:
        return np.sum(mw[None, :] * np.real(np.conj(a[0]) * b[0]), axis=1)

    def _fill_all_missing(indices: np.ndarray) -> None:
        work_c[indices] = initial_value

    def _solve_non_trivial(
        indices: np.ndarray, valid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        orig = np.ascontiguousarray(work_c[indices], dtype=np.float64)
        val_flat = orig[:, valid]
        mu = np.mean(val_flat, axis=1)
        val_std = np.std(val_flat, axis=1)
        val_max_abs = np.max(np.abs(val_flat), axis=1)
        scale = np.maximum(val_std, np.maximum(1e-12 * val_max_abs, 1e-30))

        m_float = valid.astype(np.float64)
        mu_bc = mu.reshape((len(indices),) + (1,) * (orig.ndim - 1))
        obs_centered = np.where(valid[None, ...], orig - mu_bc, 0.0)
        rhs = _call_backend(
            core.grdtospec,
            np.ascontiguousarray(m_float[None, ...] * obs_centered, dtype=np.float64),
            ntrunc=ntrunc,
            south_to_north=s2n,
            operation_name="spectral gridfill grdtospec",
        )

        f_v = float(np.mean(m_float))
        pinv = 1.0 / np.maximum(f_v + reg_diag, 1e-30)

        def _apply_op(
            p_act: tuple[np.ndarray, ...],
        ) -> tuple[np.ndarray, ...]:
            g_act = _call_backend(
                core.spectogrd,
                np.ascontiguousarray(p_act[0], dtype=np.complex128),
                south_to_north=s2n,
                operation_name="spectral gridfill spectogrd",
            )
            ap_act = (
                _call_backend(
                    core.grdtospec,
                    np.ascontiguousarray(m_float[None, ...] * g_act, dtype=np.float64),
                    ntrunc=ntrunc,
                    south_to_north=s2n,
                    operation_name="spectral gridfill grdtospec",
                )
                + reg_diag[None, :] * p_act[0]
            )
            return (ap_act,)

        (x,), converged, n_iters, rel_res, abs_res = _solve_preconditioned_cg(
            (rhs,), pinv, _apply_op, _dot, rtol, max_iter
        )

        u_rec = _call_backend(
            core.spectogrd,
            np.ascontiguousarray(x, dtype=np.complex128),
            south_to_north=s2n,
            operation_name="spectral gridfill spectogrd",
        )
        u_rec = u_rec + mu_bc
        filled = np.where(valid[None, ...], orig, u_rec)
        work_c[indices] = filled.astype(work_c.dtype, copy=False)
        return converged, n_iters, rel_res, abs_res, scale

    return _run_spectral_fill_groups(
        nt=nt,
        mask_c=mask_c,
        shared_mask=shared_mask,
        geom=geom,
        return_info=return_info,
        fill_all_missing=_fill_all_missing,
        solve_non_trivial=_solve_non_trivial,
    )


def _spectral_fill_vector_batch(
    u_c: np.ndarray,
    v_c: np.ndarray,
    mask_c: np.ndarray,
    shared_mask: np.ndarray | None,
    geom: _GridGeometry,
    rsphere: float,
    core: Any,
    ntrunc: int,
    spectral_reg: float,
    rtol: float,
    max_iter: int,
    initial_value: float,
    return_info: bool,
) -> GridFillInfo:
    """Native skyborn-spharm vector (vrt, div) CG-Sobolev H^2 inpainting."""
    nt = u_c.shape[0]
    if nt == 0:
        return _aggregate_infos([], "spectral")

    indxm, indxn = getspecindx(ntrunc)
    mw = np.where(indxm == 0, 1.0, 2.0)
    nn1 = np.maximum(1.0, (indxn * (indxn + 1)).astype(np.float64))
    ke_w = mw * (rsphere * rsphere) / nn1
    ke_w[indxn == 0] = 0.0
    reg_mult = spectral_reg * (nn1**2)
    s2n = geom.south_to_north

    def _dot_vec(a: tuple[np.ndarray, ...], b: tuple[np.ndarray, ...]) -> np.ndarray:
        term = np.real(np.conj(a[0]) * b[0]) + np.real(np.conj(a[1]) * b[1])
        return np.sum(ke_w[None, :] * term, axis=1)

    def _fill_all_missing(indices: np.ndarray) -> None:
        u_c[indices] = initial_value
        v_c[indices] = initial_value

    def _solve_non_trivial(
        indices: np.ndarray, valid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u_orig = np.ascontiguousarray(u_c[indices], dtype=np.float64)
        v_orig = np.ascontiguousarray(v_c[indices], dtype=np.float64)
        spd_valid = np.hypot(u_orig[:, valid], v_orig[:, valid])
        scale = np.maximum(
            np.std(spd_valid, axis=1),
            np.maximum(1e-12 * np.max(spd_valid, axis=1), 1e-30),
        )

        m_float = valid.astype(np.float64)
        u_obs = np.where(valid[None, ...], u_orig, 0.0)
        v_obs = np.where(valid[None, ...], v_orig, 0.0)
        bv, bd = _call_backend(
            core.getvrtdivspec,
            np.ascontiguousarray(m_float[None, ...] * u_obs, dtype=np.float64),
            np.ascontiguousarray(m_float[None, ...] * v_obs, dtype=np.float64),
            ntrunc=ntrunc,
            south_to_north=s2n,
            operation_name="spectral vector gridfill getvrtdivspec",
        )

        f_v = float(np.mean(m_float))
        pinv = 1.0 / np.maximum(f_v + reg_mult, 1e-30)
        pinv[indxn == 0] = 0.0

        def _apply_op(
            p_act: tuple[np.ndarray, ...],
        ) -> tuple[np.ndarray, ...]:
            ug_act, vg_act = _call_backend(
                core.getuv,
                np.ascontiguousarray(p_act[0], dtype=np.complex128),
                np.ascontiguousarray(p_act[1], dtype=np.complex128),
                south_to_north=s2n,
                operation_name="spectral vector gridfill getuv",
            )
            apv, apd = _call_backend(
                core.getvrtdivspec,
                np.ascontiguousarray(m_float[None, ...] * ug_act, dtype=np.float64),
                np.ascontiguousarray(m_float[None, ...] * vg_act, dtype=np.float64),
                ntrunc=ntrunc,
                south_to_north=s2n,
                operation_name="spectral vector gridfill getvrtdivspec",
            )
            return (
                apv + reg_mult[None, :] * p_act[0],
                apd + reg_mult[None, :] * p_act[1],
            )

        (xv, xd), converged, n_iters, rel_res, abs_res = _solve_preconditioned_cg(
            (bv, bd), pinv, _apply_op, _dot_vec, rtol, max_iter
        )

        u_rec, v_rec = _call_backend(
            core.getuv,
            np.ascontiguousarray(xv, dtype=np.complex128),
            np.ascontiguousarray(xd, dtype=np.complex128),
            south_to_north=s2n,
            operation_name="spectral vector gridfill getuv",
        )
        u_c[indices] = np.where(valid[None, ...], u_orig, u_rec).astype(u_c.dtype, copy=False)
        v_c[indices] = np.where(valid[None, ...], v_orig, v_rec).astype(v_c.dtype, copy=False)
        return converged, n_iters, rel_res, abs_res, scale

    return _run_spectral_fill_groups(
        nt=nt,
        mask_c=mask_c,
        shared_mask=shared_mask,
        geom=geom,
        return_info=return_info,
        fill_all_missing=_fill_all_missing,
        solve_non_trivial=_solve_non_trivial,
    )


def _uv_to_cartesian_batch(
    u_c: np.ndarray, v_c: np.ndarray, geom: _GridGeometry
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert tangent winds (u, v) to 3D Cartesian (Vx, Vy, Vz) on 2D grids."""
    assert geom.lon_rad is not None
    lat_rad = (0.5 * math.pi) - geom.colat_rad
    sin_phi = np.sin(lat_rad)[:, None]
    cos_phi = np.cos(lat_rad)[:, None]
    sin_lam = np.sin(geom.lon_rad)[None, :]
    cos_lam = np.cos(geom.lon_rad)[None, :]
    vx = -u_c * sin_lam[None, ...] - v_c * (sin_phi * cos_lam)[None, ...]
    vy = u_c * cos_lam[None, ...] - v_c * (sin_phi * sin_lam)[None, ...]
    vz = v_c * cos_phi[None, ...]
    return (
        np.ascontiguousarray(vx, dtype=u_c.dtype),
        np.ascontiguousarray(vy, dtype=u_c.dtype),
        np.ascontiguousarray(vz, dtype=u_c.dtype),
    )


def _cartesian_to_uv_batch(
    vx: np.ndarray, vy: np.ndarray, vz: np.ndarray, geom: _GridGeometry
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D Cartesian vectors back to spherical tangent winds (u, v)."""
    assert geom.lon_rad is not None
    lat_rad = (0.5 * math.pi) - geom.colat_rad
    sin_phi = np.sin(lat_rad)[:, None]
    cos_phi = np.cos(lat_rad)[:, None]
    sin_lam = np.sin(geom.lon_rad)[None, :]
    cos_lam = np.cos(geom.lon_rad)[None, :]
    u_c = -vx * sin_lam[None, ...] + vy * cos_lam[None, ...]
    v_c = -vx * (sin_phi * cos_lam)[None, ...] - vy * (sin_phi * sin_lam)[None, ...] + vz * cos_phi[None, ...]
    return u_c, v_c


def _run_pde_or_poisson_scalar(
    work_c: np.ndarray,
    mask_c: np.ndarray,
    shared_mask: np.ndarray | None,
    geom: _GridGeometry,
    *,
    method: str,
    init_mode: str,
    initial_value: float,
    tol_val: float,
    max_iter_val: int | None,
    relax_val: float | None,
    length_scale_rad: float | None,
    blend_alpha: float,
    blend_length: float,
    return_info: bool = True,
) -> GridFillInfo:
    """Dispatch scalar PDE or planar Poisson SOR fill to `skybornbackend.gridfill._gridfill`."""
    nt = work_c.shape[0]
    if nt == 0:
        return _aggregate_infos([], method)

    gf_be = _gridfill_backend()
    supports_global_mean = _backend_supports_global_mean(gf_be)
    masks_arg = (
        np.ascontiguousarray(shared_mask, dtype=np.int32)
        if shared_mask is not None
        else np.ascontiguousarray(mask_c, dtype=np.int32)
    )
    be_init_mode = _map_backend_init_mode(init_mode, supports_global_mean=supports_global_mean)

    if method == "poisson":
        if not np.isfinite(work_c).all():
            for k in range(nt):
                m_k = mask_c[k]
                bad = m_k & ~np.isfinite(work_c[k])
                if np.any(bad):
                    if init_mode == "value":
                        fill_v = initial_value
                    else:
                        valid_k = ~m_k
                        fill_v = float(np.mean(work_c[k][valid_k])) if np.any(valid_k) else initial_value
                    work_c[k][bad] = fill_v

        scales = np.empty(nt, dtype=np.float64)
        n_missings = np.empty(nt, dtype=np.int64)
        gap_radii = np.zeros(nt, dtype=np.int64)
        shared_gap = (
            _compute_gap_radius_fallback(shared_mask, is_reduced=False)
            if (return_info and shared_mask is not None)
            else None
        )
        for k in range(nt):
            mk = shared_mask if shared_mask is not None else mask_c[k]
            nm = int(np.count_nonzero(mk))
            n_missings[k] = nm
            valid_vals = work_c[k][~mk]
            valid_vals = valid_vals[np.isfinite(valid_vals)]
            if valid_vals.size == 0:
                scales[k] = 1.0
            else:
                v64 = np.asarray(valid_vals, dtype=np.float64)
                scales[k] = max(float(np.std(v64)), 1e-12 * float(np.max(np.abs(v64))), 1e-30)
            if return_info:
                gap_radii[k] = (
                    shared_gap
                    if shared_gap is not None
                    else _compute_gap_radius_fallback(mk, is_reduced=False)
                )

        relaxc_used = 0.6 if relax_val is None else relax_val
        itermax_used = 500 if max_iter_val is None else max_iter_val
        if init_mode == "global_mean" and not supports_global_mean:
            numiter_list: list[int] = []
            resmax_list: list[float] = []
            for k in range(nt):
                mk = shared_mask if shared_mask is not None else mask_c[k]
                mean_k = _slice_global_valid_mean(work_c[k], mk)
                mk_i32 = (
                    masks_arg
                    if shared_mask is not None
                    else np.ascontiguousarray(mask_c[k : k + 1], dtype=np.int32)
                )
                ni_k, rm_k = _call_backend(
                    gf_be.poisson_fill_corder,
                    work_c[k : k + 1],
                    masks=mk_i32,
                    relaxc=relaxc_used,
                    tolerance=tol_val,
                    itermax=itermax_used,
                    cyclic=True,
                    init_mode="constant",
                    initial_value=mean_k,
                    operation_name="gridfill poisson",
                )
                numiter_list.append(int(ni_k[0]))
                resmax_list.append(float(rm_k[0]))
            numiter_arr = np.asarray(numiter_list, dtype=np.int64)
            resmax_arr = np.asarray(resmax_list, dtype=np.float64)
        else:
            numiter_arr, resmax_arr = _call_backend(
                gf_be.poisson_fill_corder,
                work_c,
                masks=masks_arg,
                relaxc=relaxc_used,
                tolerance=tol_val,
                itermax=itermax_used,
                cyclic=True,
                init_mode=be_init_mode,
                initial_value=initial_value,
                operation_name="gridfill poisson",
            )

        infos = []
        for k in range(nt):
            nm = int(n_missings[k])
            abs_res = float(resmax_arr[k])
            rel_res = 0.0 if nm == 0 else abs_res / float(scales[k])
            infos.append(
                {
                    "converged": nm == 0 or abs_res <= tol_val,
                    "n_iter": int(numiter_arr[k]),
                    "rel_residual": rel_res,
                    "abs_residual": abs_res,
                    "est_error": abs_res,
                    "gap_radius": int(gap_radii[k]),
                    "omega_used": relaxc_used,
                    "n_missing": nm,
                }
            )
        return _aggregate_infos(infos, method)

    if geom.is_reduced:
        pl_i64 = np.ascontiguousarray(geom.pl_data, dtype=np.int64)
        if init_mode == "global_mean" and not supports_global_mean:
            all_infos: list[dict[str, Any]] = []
            for k in range(nt):
                mk = shared_mask if shared_mask is not None else mask_c[k]
                mean_k = _slice_global_valid_mean(work_c[k], mk)
                mk_i32 = (
                    masks_arg
                    if shared_mask is not None
                    else np.ascontiguousarray(mask_c[k : k + 1], dtype=np.int32)
                )
                raw_k = _call_backend(
                    gf_be.reduced_gaussian_poisson_fill,
                    work_c[k : k + 1],
                    pl_i64,
                    geom.colat_rad,
                    masks=mk_i32,
                    omega=relax_val,
                    init_mode="constant",
                    initial_value=mean_k,
                    method=method,
                    tol=tol_val,
                    max_iter=max_iter_val,
                    length_scale_rad=length_scale_rad,
                    blend_alpha=blend_alpha,
                    blend_length_rad=blend_length,
                    return_info=True,
                    operation_name="gridfill reduced",
                )
                all_infos.extend(raw_k if isinstance(raw_k, list) else [raw_k])
            return _aggregate_infos(all_infos, method)

        raw_info = _call_backend(
            gf_be.reduced_gaussian_poisson_fill,
            work_c,
            pl_i64,
            geom.colat_rad,
            masks=masks_arg,
            omega=relax_val,
            init_mode=be_init_mode,
            initial_value=initial_value,
            method=method,
            tol=tol_val,
            max_iter=max_iter_val,
            length_scale_rad=length_scale_rad,
            blend_alpha=blend_alpha,
            blend_length_rad=blend_length,
            return_info=True,
            operation_name="gridfill reduced",
        )
        return _normalize_backend_infos(raw_info, nt, method)

    if init_mode == "global_mean" and not supports_global_mean:
        all_infos = []
        for k in range(nt):
            mk = shared_mask if shared_mask is not None else mask_c[k]
            mean_k = _slice_global_valid_mean(work_c[k], mk)
            mk_i32 = (
                masks_arg
                if shared_mask is not None
                else np.ascontiguousarray(mask_c[k : k + 1], dtype=np.int32)
            )
            raw_k = _call_backend(
                gf_be.spherical_poisson_fill,
                work_c[k : k + 1],
                geom.colat_rad,
                masks=mk_i32,
                omega=relax_val,
                init_mode="constant",
                initial_value=mean_k,
                method=method,
                tol=tol_val,
                max_iter=max_iter_val,
                length_scale_rad=length_scale_rad,
                blend_alpha=blend_alpha,
                blend_length_rad=blend_length,
                return_info=True,
                operation_name="gridfill regular",
            )
            all_infos.extend(raw_k if isinstance(raw_k, list) else [raw_k])
        return _aggregate_infos(all_infos, method)

    raw_info = _call_backend(
        gf_be.spherical_poisson_fill,
        work_c,
        geom.colat_rad,
        masks=masks_arg,
        omega=relax_val,
        init_mode=be_init_mode,
        initial_value=initial_value,
        method=method,
        tol=tol_val,
        max_iter=max_iter_val,
        length_scale_rad=length_scale_rad,
        blend_alpha=blend_alpha,
        blend_length_rad=blend_length,
        return_info=True,
        operation_name="gridfill regular",
    )
    return _normalize_backend_infos(raw_info, nt, method)


def _run_pde_or_poisson_vector(
    u_c: np.ndarray,
    v_c: np.ndarray,
    mask_c: np.ndarray,
    shared_mask: np.ndarray | None,
    geom: _GridGeometry,
    *,
    method: str,
    eff_vector_mode: str,
    init_mode: str,
    initial_value: float,
    tol_val: float,
    max_iter_val: int | None,
    relax_val: float | None,
    length_scale_rad: float | None,
    blend_alpha: float,
    blend_length: float,
    return_info: bool = True,
) -> GridFillInfo:
    """Dispatch vector PDE or planar Poisson SOR fill to `skybornbackend.gridfill._gridfill`."""
    if u_c.shape[0] == 0:
        return _aggregate_infos([], method)

    gf_be = _gridfill_backend()
    supports_global_mean = _backend_supports_global_mean(gf_be)
    masks_arg = (
        np.ascontiguousarray(shared_mask, dtype=np.int32)
        if shared_mask is not None
        else np.ascontiguousarray(mask_c, dtype=np.int32)
    )
    be_init_mode = _map_backend_init_mode(init_mode, supports_global_mean=supports_global_mean)

    if eff_vector_mode == "component":
        info_u = _run_pde_or_poisson_scalar(
            u_c,
            mask_c,
            shared_mask,
            geom,
            method=method,
            init_mode=init_mode,
            initial_value=initial_value,
            tol_val=tol_val,
            max_iter_val=max_iter_val,
            relax_val=relax_val,
            length_scale_rad=length_scale_rad,
            blend_alpha=blend_alpha,
            blend_length=blend_length,
            return_info=return_info,
        )
        info_v = _run_pde_or_poisson_scalar(
            v_c,
            mask_c,
            shared_mask,
            geom,
            method=method,
            init_mode=init_mode,
            initial_value=initial_value,
            tol_val=tol_val,
            max_iter_val=max_iter_val,
            relax_val=relax_val,
            length_scale_rad=length_scale_rad,
            blend_alpha=blend_alpha,
            blend_length=blend_length,
            return_info=return_info,
        )
        return GridFillInfo(
            converged=info_u.converged and info_v.converged,
            n_iter=max(info_u.n_iter, info_v.n_iter),
            rel_residual=max(info_u.rel_residual, info_v.rel_residual),
            abs_residual=max(info_u.abs_residual, info_v.abs_residual),
            est_error=max(info_u.est_error, info_v.est_error),
            gap_radius=max(info_u.gap_radius, info_v.gap_radius),
            omega_used=info_u.omega_used,
            n_missing=info_u.n_missing,
            method=method,
        )

    if method == "poisson":
        # Explicit vector_mode="cartesian" with poisson
        vx, vy, vz = _uv_to_cartesian_batch(u_c, v_c, geom)
        infos = []
        for comp in (vx, vy, vz):
            infos.append(
                _run_pde_or_poisson_scalar(
                    comp,
                    mask_c,
                    shared_mask,
                    geom,
                    method="poisson",
                    init_mode=init_mode,
                    initial_value=initial_value,
                    tol_val=tol_val,
                    max_iter_val=max_iter_val,
                    relax_val=relax_val,
                    length_scale_rad=length_scale_rad,
                    blend_alpha=blend_alpha,
                    blend_length=blend_length,
                    return_info=return_info,
                )
            )
        u_out, v_out = _cartesian_to_uv_batch(vx, vy, vz, geom)
        valid = ~mask_c
        u_c[:] = np.where(valid, u_c, u_out)
        v_c[:] = np.where(valid, v_c, v_out)
        return GridFillInfo(
            converged=all(x.converged for x in infos),
            n_iter=max(x.n_iter for x in infos),
            rel_residual=max(x.rel_residual for x in infos),
            abs_residual=max(x.abs_residual for x in infos),
            est_error=max(x.est_error for x in infos),
            gap_radius=max(x.gap_radius for x in infos),
            omega_used=infos[0].omega_used,
            n_missing=infos[0].n_missing,
            method=method,
        )

    if geom.is_reduced:
        pl_i64 = np.ascontiguousarray(geom.pl_data, dtype=np.int64)
        raw_info = _call_backend(
            gf_be.reduced_gaussian_poisson_fill_uv,
            u_c,
            v_c,
            pl_i64,
            geom.colat_rad,
            lon_rad=None,
            masks=masks_arg,
            omega=relax_val,
            tol=tol_val,
            max_iter=max_iter_val,
            init_mode=be_init_mode,
            initial_value=initial_value,
            method=method,
            length_scale_rad=length_scale_rad,
            blend_alpha=blend_alpha,
            blend_length_rad=blend_length,
            return_info=True,
            operation_name="gridfill_vector reduced",
        )
        return _normalize_backend_infos(raw_info, u_c.shape[0], method)

    raw_info = _call_backend(
        gf_be.spherical_poisson_fill_uv,
        u_c,
        v_c,
        geom.colat_rad,
        geom.lon_rad,
        masks=masks_arg,
        omega=relax_val,
        tol=tol_val,
        max_iter=max_iter_val,
        init_mode=be_init_mode,
        initial_value=initial_value,
        method=method,
        length_scale_rad=length_scale_rad,
        blend_alpha=blend_alpha,
        blend_length_rad=blend_length,
        return_info=True,
        operation_name="gridfill_vector regular",
    )
    return _normalize_backend_infos(raw_info, u_c.shape[0], method)


class GridFillPlan:
    """Reusable fixed-mask gap-filling plan for repeated multi-time/level fields.

    Precomputes grid stencil weights, BFS gap radius, optimal relaxation /
    preconditioner operators (or caches SHT core metadata for ``"spectral"``)
    once for a given mask and grid geometry.
    """

    def __init__(
        self,
        mask: ArrayLike,
        *,
        gridtype: str = "regular",
        lat: FloatArray | None = None,
        pl: IntArray | None = None,
        rsphere: float = DEFAULT_EARTH_RADIUS,
        method: FillMethod = "auto",
        init: InitMode = "zonal_mean",
        initial_value: float = 0.0,
        tol: str | float = "auto",
        max_iter: str | int = "auto",
        relax: float | None = None,
        length_scale: float | None = None,
        blend_alpha: float = 0.5,
        blend_length: float = 0.05,
        ntrunc: int | None = None,
        spectral_reg: float = 1e-6,
        layout: LayoutMode = "auto",
        lat_order: LatOrderMode = "auto",
        precision: PrecisionMode = "auto",
        vector_mode: VectorMode = "auto",
        _core: Any = None,
    ) -> None:
        mask_arr = np.ascontiguousarray(np.asarray(mask, dtype=bool))
        params = _validate_gridfill_params(
            method=method,
            init=init,
            initial_value=initial_value,
            rsphere=rsphere,
            tol=tol,
            max_iter=max_iter,
            relax=relax,
            length_scale=length_scale,
            blend_alpha=blend_alpha,
            blend_length=blend_length,
            spectral_reg=spectral_reg,
            layout=layout,
            lat_order=lat_order,
            precision=precision,
            vector_mode=vector_mode,
        )
        assert params.vector_mode is not None
        req_method = params.method
        self.requested_method = req_method
        self.vector_mode = params.vector_mode
        self.init = init
        self.init_mode, self.initial_value = params.init_mode, params.initial_value
        self.rsphere = params.rsphere
        self.tol_val = params.tol_val
        self.max_iter_val = params.max_iter_val
        self.relax_val = params.relax_val
        self.length_scale_rad = params.length_scale_rad
        self.blend_alpha = params.blend_alpha
        self.blend_length = params.blend_length
        self.spectral_reg = params.spectral_reg
        self.layout = params.layout
        self.precision = params.precision

        if pl is not None:
            if mask_arr.ndim != 1:
                raise ValidationError(
                    f"mask for reduced_gaussian GridFillPlan must be 1D (npoints,), got {mask_arr.shape}"
                )
            pl_arr = _validate_pl(pl)
            if mask_arr.shape[0] != int(pl_arr.sum()):
                raise ValidationError(
                    f"mask length {mask_arr.shape[0]} does not match sum(pl)={int(pl_arr.sum())}"
                )
            nlat = int(pl_arr.size)
            nlon = None
        else:
            if mask_arr.ndim != 2:
                raise ValidationError(
                    f"mask for regular/gaussian GridFillPlan must be 2D (nlat, nlon), got {mask_arr.shape}"
                )
            nlat, nlon = int(mask_arr.shape[0]), int(mask_arr.shape[1])

        self._geom = _resolve_grid_geometry(
            gridtype=gridtype,
            nlat=nlat,
            nlon=nlon,
            lat=lat,
            pl=pl,
            lat_order=lat_order,
        )
        self.mask = mask_arr
        self.spatial_shape = mask_arr.shape
        self.gridtype = self._geom.gridtype
        self.south_to_north = self._geom.south_to_north
        self.n_missing = int(np.count_nonzero(mask_arr))

        self._core = _core
        self._rust_plan = None
        self.method = req_method
        self._build_backend_plan()
        if req_method == "auto":
            known_rad = int(self._rust_plan.gap_radius) if self._rust_plan is not None else None
            self.method = _resolve_auto_method(
                None,
                mask_arr,
                self._geom,
                for_transform=False,
                known_gap_radius=known_rad,
            )
        self.ntrunc = _validate_method_geometry(self.method, self.vector_mode, self._geom, ntrunc)

    def _build_backend_plan(self) -> None:
        if self.method == "spectral" or self.vector_mode == "spectral":
            if self._core is None:
                self._core = _create_sht_core(self._geom, self.rsphere)
        if self.method in _PDE_METHODS or self.method == "auto":
            gf_be = _gridfill_backend()
            mask_i32 = np.ascontiguousarray(self.mask, dtype=np.int32)
            if self._geom.is_reduced:
                pl_i64 = np.ascontiguousarray(self._geom.pl_data, dtype=np.int64)
                self._rust_plan = _call_backend(
                    gf_be.ReducedPlan,
                    pl_i64,
                    self._geom.colat_rad,
                    mask_i32,
                    operation_name="ReducedPlan initialization",
                )
            else:
                self._rust_plan = _call_backend(
                    gf_be.SphericalPlan,
                    self._geom.colat_rad,
                    mask_i32,
                    operation_name="SphericalPlan initialization",
                )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_rust_plan"] = None
        state["_core"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._rust_plan = None
        self._core = None
        self._build_backend_plan()

    def _prepare_scalar_work(
        self, data: FloatArray, inplace: bool, op_name: str
    ) -> tuple[np.ndarray, np.ndarray | None, np.dtype, str, tuple[int, ...], np.ndarray]:
        raw, ma_mask, out_dtype = _extract_raw_and_ma_mask(data, inplace, self.precision, op_name)
        if self._geom.is_reduced:
            resolved_layout, batch_shape = _infer_reduced_layout_and_shape(
                raw, self.layout, self._geom.npoints, op_name
            )
        else:
            assert self._geom.nlon is not None
            resolved_layout, _, _, batch_shape = _infer_2d_layout_and_shape(
                raw,
                self.layout,
                None,
                self.mask,
                (self._geom.nlat, self._geom.nlon),
                op_name,
            )

        if (
            ma_mask is not None
            and not np.array_equal(ma_mask, self.mask)
            and ma_mask.shape == self.spatial_shape
        ):
            raise ValidationError("MaskedArray mask does not match GridFillPlan mask")

        work_c = _to_c_batch(
            raw,
            resolved_layout,
            self.spatial_shape,
            batch_shape,
            out_dtype,
            copy_if_alias=not inplace,
        )
        if work_c.shape[0] > 0:
            valid = ~self.mask
            if not np.isfinite(work_c[:, valid]).all():
                raise ValidationError(f"{op_name} encountered non-finite values outside the plan mask")
        return raw, ma_mask, out_dtype, resolved_layout, batch_shape, work_c

    def fill(
        self,
        data: FloatArray,
        *,
        inplace: bool = False,
        return_info: bool = False,
        workers: int | None = None,
    ) -> FloatArray | tuple[FloatArray, GridFillInfo]:
        """Fill missing values in ``data`` using the precomputed plan."""
        if workers is not None:
            with _set_workers(workers):
                return self.fill(data, inplace=inplace, return_info=return_info)
        raw, _, out_dtype, resolved_layout, batch_shape, work_c = self._prepare_scalar_work(
            data, inplace, "GridFillPlan.fill"
        )
        nt = work_c.shape[0]
        if nt == 0:
            info = _aggregate_infos([], self.method)
        elif self.method == "spectral":
            mask_c = np.broadcast_to(self.mask[None, ...], work_c.shape)
            info = _spectral_fill_scalar_batch(
                work_c,
                mask_c,
                self.mask,
                self._geom,
                self.rsphere,
                self._core,
                self.ntrunc if self.ntrunc is not None else self._geom.nlat - 1,
                self.spectral_reg,
                self.tol_val,
                250 if self.max_iter_val is None else self.max_iter_val,
                self.initial_value,
                return_info,
            )
        elif self.method == "poisson":
            mask_c = np.broadcast_to(self.mask[None, ...], work_c.shape)
            info = _run_pde_or_poisson_scalar(
                work_c,
                mask_c,
                self.mask,
                self._geom,
                method="poisson",
                init_mode=self.init_mode,
                initial_value=self.initial_value,
                tol_val=self.tol_val,
                max_iter_val=self.max_iter_val,
                relax_val=self.relax_val,
                length_scale_rad=self.length_scale_rad,
                blend_alpha=self.blend_alpha,
                blend_length=self.blend_length,
                return_info=return_info,
            )
        else:
            assert self._rust_plan is not None
            supports_global_mean = _backend_supports_global_mean(_gridfill_backend())
            if self.init_mode == "global_mean" and not supports_global_mean:
                all_infos: list[dict[str, Any]] = []
                for k in range(nt):
                    mean_k = _slice_global_valid_mean(work_c[k], self.mask)
                    raw_k = _call_backend(
                        self._rust_plan.fill,
                        work_c[k : k + 1],
                        method=self.method,
                        init_mode="constant",
                        initial_value=mean_k,
                        tol=self.tol_val,
                        max_iter=self.max_iter_val,
                        omega=self.relax_val,
                        length_scale_rad=self.length_scale_rad,
                        blend_alpha=self.blend_alpha,
                        blend_length_rad=self.blend_length,
                        return_info=True,
                        operation_name="GridFillPlan.fill",
                    )
                    all_infos.extend(raw_k if isinstance(raw_k, list) else [raw_k])
                info = _aggregate_infos(all_infos, self.method)
            else:
                raw_info = _call_backend(
                    self._rust_plan.fill,
                    work_c,
                    method=self.method,
                    init_mode=_map_backend_init_mode(
                        self.init_mode, supports_global_mean=supports_global_mean
                    ),
                    initial_value=self.initial_value,
                    tol=self.tol_val,
                    max_iter=self.max_iter_val,
                    omega=self.relax_val,
                    length_scale_rad=self.length_scale_rad,
                    blend_alpha=self.blend_alpha,
                    blend_length_rad=self.blend_length,
                    return_info=True,
                    operation_name="GridFillPlan.fill",
                )
                info = _normalize_backend_infos(raw_info, nt, self.method)

        if inplace:
            _write_back_inplace(raw, work_c, resolved_layout, self.spatial_shape, batch_shape)
            result = data
        else:
            result = _restore_from_c_batch(
                work_c, resolved_layout, self.spatial_shape, batch_shape, out_dtype
            )
        return (result, info) if return_info else result

    def fill_uv(
        self,
        u: FloatArray,
        v: FloatArray,
        *,
        inplace: bool = False,
        return_info: bool = False,
        vector_mode: VectorMode | None = None,
        workers: int | None = None,
    ) -> tuple[FloatArray, FloatArray] | tuple[FloatArray, FloatArray, GridFillInfo]:
        """Fill missing values in paired vector wind components ``(u, v)``."""
        if workers is not None:
            with _set_workers(workers):
                return self.fill_uv(
                    u,
                    v,
                    inplace=inplace,
                    return_info=return_info,
                    vector_mode=vector_mode,
                )
        eff_vm = self.vector_mode if vector_mode is None else _validate_vector_mode(vector_mode)
        if eff_vm == "auto":
            if self.method == "spectral":
                eff_vm = "spectral"
            elif self.method == "poisson":
                eff_vm = "component"
            else:
                eff_vm = "cartesian"
        _validate_method_geometry(self.method, eff_vm, self._geom, self.ntrunc)

        u_raw, _, u_dtype = _extract_raw_and_ma_mask(u, inplace, self.precision, "u")
        v_raw, _, v_dtype = _extract_raw_and_ma_mask(v, inplace, self.precision, "v")
        if u_raw.shape != v_raw.shape:
            raise ValidationError("u and v must have the same shape")
        shared_out_dtype = (
            u_raw.dtype if inplace else _resolve_public_real_dtype(self.precision, u_raw, v_raw)
        )
        if inplace and u_raw.dtype != v_raw.dtype:
            raise ValidationError(
                f"inplace=True requires matching dtypes for u and v, got {u_raw.dtype} and {v_raw.dtype}"
            )

        if self._geom.is_reduced:
            resolved_layout, batch_shape = _infer_reduced_layout_and_shape(
                u_raw, self.layout, self._geom.npoints, "GridFillPlan.fill_uv"
            )
        else:
            assert self._geom.nlon is not None
            resolved_layout, _, _, batch_shape = _infer_2d_layout_and_shape(
                u_raw,
                self.layout,
                None,
                self.mask,
                (self._geom.nlat, self._geom.nlon),
                "GridFillPlan.fill_uv",
            )

        u_c = _to_c_batch(
            u_raw,
            resolved_layout,
            self.spatial_shape,
            batch_shape,
            shared_out_dtype,
            copy_if_alias=not inplace,
        )
        v_c = _to_c_batch(
            v_raw,
            resolved_layout,
            self.spatial_shape,
            batch_shape,
            shared_out_dtype,
            copy_if_alias=not inplace,
        )
        nt = u_c.shape[0]
        if nt > 0:
            valid = ~self.mask
            if not (np.isfinite(u_c[:, valid]).all() and np.isfinite(v_c[:, valid]).all()):
                raise ValidationError(
                    "GridFillPlan.fill_uv encountered non-finite values outside the plan mask"
                )

        if nt == 0:
            info = _aggregate_infos([], self.method)
        elif eff_vm == "spectral":
            if self._core is None:
                self._core = _create_sht_core(self._geom, self.rsphere)
            ntrunc_use = self.ntrunc if self.ntrunc is not None else self._geom.nlat - 1
            mask_c = np.broadcast_to(self.mask[None, ...], u_c.shape)
            info = _spectral_fill_vector_batch(
                u_c,
                v_c,
                mask_c,
                self.mask,
                self._geom,
                self.rsphere,
                self._core,
                ntrunc_use,
                self.spectral_reg,
                self.tol_val if self.method == "spectral" else 1e-6,
                250 if self.max_iter_val is None else self.max_iter_val,
                self.initial_value,
                return_info,
            )
        elif eff_vm == "cartesian" and self.method in _PDE_METHODS:
            assert self._rust_plan is not None
            supports_global_mean = _backend_supports_global_mean(_gridfill_backend())
            be_init_mode = _map_backend_init_mode(self.init_mode, supports_global_mean=supports_global_mean)
            if self._geom.is_reduced:
                raw_info = _call_backend(
                    self._rust_plan.fill_uv,
                    u_c,
                    v_c,
                    lon_rad=None,
                    method=self.method,
                    init_mode=be_init_mode,
                    initial_value=self.initial_value,
                    tol=self.tol_val,
                    max_iter=self.max_iter_val,
                    omega=self.relax_val,
                    length_scale_rad=self.length_scale_rad,
                    blend_alpha=self.blend_alpha,
                    blend_length_rad=self.blend_length,
                    return_info=True,
                    operation_name="GridFillPlan.fill_uv",
                )
            else:
                raw_info = _call_backend(
                    self._rust_plan.fill_uv,
                    u_c,
                    v_c,
                    self._geom.lon_rad,
                    method=self.method,
                    init_mode=be_init_mode,
                    initial_value=self.initial_value,
                    tol=self.tol_val,
                    max_iter=self.max_iter_val,
                    omega=self.relax_val,
                    length_scale_rad=self.length_scale_rad,
                    blend_alpha=self.blend_alpha,
                    blend_length_rad=self.blend_length,
                    return_info=True,
                    operation_name="GridFillPlan.fill_uv",
                )
            info = _normalize_backend_infos(raw_info, nt, self.method)
        else:
            mask_c = np.broadcast_to(self.mask[None, ...], u_c.shape)
            info = _run_pde_or_poisson_vector(
                u_c,
                v_c,
                mask_c,
                self.mask,
                self._geom,
                method=self.method,
                eff_vector_mode=eff_vm,
                init_mode=self.init_mode,
                initial_value=self.initial_value,
                tol_val=self.tol_val,
                max_iter_val=self.max_iter_val,
                relax_val=self.relax_val,
                length_scale_rad=self.length_scale_rad,
                blend_alpha=self.blend_alpha,
                blend_length=self.blend_length,
                return_info=return_info,
            )

        if inplace:
            _write_back_inplace(u_raw, u_c, resolved_layout, self.spatial_shape, batch_shape)
            _write_back_inplace(v_raw, v_c, resolved_layout, self.spatial_shape, batch_shape)
            u_res, v_res = u, v
        else:
            u_res = _restore_from_c_batch(
                u_c, resolved_layout, self.spatial_shape, batch_shape, shared_out_dtype
            )
            v_res = _restore_from_c_batch(
                v_c, resolved_layout, self.spatial_shape, batch_shape, shared_out_dtype
            )

        return (u_res, v_res, info) if return_info else (u_res, v_res)


@dataclass(frozen=True)
class _ValidatedGridFillParams:
    method: str
    vector_mode: str | None
    init_mode: str
    initial_value: float
    rsphere: float
    tol_val: float
    max_iter_val: int | None
    relax_val: float | None
    length_scale_rad: float | None
    blend_alpha: float
    blend_length: float
    spectral_reg: float
    layout: str
    precision: str


def _validate_gridfill_params(
    *,
    method: FillMethod,
    init: InitMode,
    initial_value: float,
    rsphere: float,
    tol: str | float,
    max_iter: str | int,
    relax: float | None,
    length_scale: float | None,
    blend_alpha: float,
    blend_length: float,
    spectral_reg: float,
    layout: LayoutMode,
    lat_order: LatOrderMode,
    precision: PrecisionMode,
    vector_mode: VectorMode | None = None,
) -> _ValidatedGridFillParams:
    """Validate common scalar, vector, and plan gridfill parameters in exact order."""
    norm_method = _validate_method(method)
    norm_vector_mode = _validate_vector_mode(vector_mode) if vector_mode is not None else None
    init_mode, init_val = _validate_init_mode(init, initial_value)
    rsphere_val = _validate_rsphere(rsphere)
    tol_val = _validate_tol(tol, norm_method)
    max_iter_val = _validate_max_iter(max_iter, norm_method)
    relax_val = _validate_relax(relax, norm_method)
    length_scale_rad, ba, bl, sr = _validate_pde_params(
        norm_method,
        rsphere_val,
        length_scale,
        blend_alpha,
        blend_length,
        spectral_reg,
    )
    norm_layout = _validate_layout(layout)
    _validate_lat_order(lat_order)
    norm_precision = _validate_precision(precision)
    return _ValidatedGridFillParams(
        method=norm_method,
        vector_mode=norm_vector_mode,
        init_mode=init_mode,
        initial_value=init_val,
        rsphere=rsphere_val,
        tol_val=tol_val,
        max_iter_val=max_iter_val,
        relax_val=relax_val,
        length_scale_rad=length_scale_rad,
        blend_alpha=ba,
        blend_length=bl,
        spectral_reg=sr,
        layout=norm_layout,
        precision=norm_precision,
    )


def _validate_plan_and_masks(
    plan: Any,
    mask: ArrayLike | None,
    *,
    mask_u: ArrayLike | None = None,
    mask_v: ArrayLike | None = None,
) -> GridFillPlan:
    """Validate a caller-supplied GridFillPlan and any accompanying mask arguments."""
    if not isinstance(plan, GridFillPlan):
        raise ValidationError(f"plan must be a GridFillPlan instance, got {type(plan).__name__}")
    if mask is not None:
        m_check = np.asarray(mask, dtype=bool)
        if m_check.shape != plan.mask.shape or not np.array_equal(m_check, plan.mask):
            raise ValidationError("mask does not match the provided GridFillPlan mask")
    if mask_u is not None or mask_v is not None:
        raise ValidationError("mask_u/mask_v cannot be passed alongside a fixed GridFillPlan")
    return plan


def _gridfill_impl(
    data: FloatArray,
    *,
    mask: ArrayLike | None = None,
    gridtype: str = "regular",
    lat: FloatArray | None = None,
    pl: IntArray | None = None,
    rsphere: float = DEFAULT_EARTH_RADIUS,
    method: FillMethod = "auto",
    init: InitMode = "zonal_mean",
    initial_value: float = 0.0,
    tol: str | float = "auto",
    max_iter: str | int = "auto",
    relax: float | None = None,
    length_scale: float | None = None,
    blend_alpha: float = 0.5,
    blend_length: float = 0.05,
    ntrunc: int | None = None,
    spectral_reg: float = 1e-6,
    layout: LayoutMode = "auto",
    lat_order: LatOrderMode = "auto",
    precision: PrecisionMode = "auto",
    inplace: bool = False,
    return_info: bool = False,
    plan: GridFillPlan | None = None,
    _core: Any = None,
    _expected_spatial: tuple[int, int] | None = None,
    _for_transform: bool = False,
) -> FloatArray | tuple[FloatArray, GridFillInfo]:
    """Internal scalar gap-filling driver shared by standalone and instance methods."""
    if plan is not None:
        checked_plan = _validate_plan_and_masks(plan, mask)
        return checked_plan.fill(data, inplace=inplace, return_info=return_info)

    params = _validate_gridfill_params(
        method=method,
        init=init,
        initial_value=initial_value,
        rsphere=rsphere,
        tol=tol,
        max_iter=max_iter,
        relax=relax,
        length_scale=length_scale,
        blend_alpha=blend_alpha,
        blend_length=blend_length,
        spectral_reg=spectral_reg,
        layout=layout,
        lat_order=lat_order,
        precision=precision,
    )
    norm_method = params.method
    init_mode, init_val = params.init_mode, params.initial_value
    rsphere_val = params.rsphere
    tol_val = params.tol_val
    max_iter_val = params.max_iter_val
    relax_val = params.relax_val
    length_scale_rad = params.length_scale_rad
    ba = params.blend_alpha
    bl = params.blend_length
    sr = params.spectral_reg
    norm_layout = params.layout
    norm_precision = params.precision

    raw, ma_mask, out_dtype = _extract_raw_and_ma_mask(data, inplace, norm_precision, "data")
    mask_preview = None if mask is None else np.asarray(mask, dtype=bool)

    if pl is not None or str(gridtype).lower() in ("reduced_gaussian", "reduced"):
        if pl is None:
            raise ValidationError("pl must be provided for reduced_gaussian grids")
        pl_arr = _validate_pl(pl)
        nlat = int(pl_arr.size)
        nlon = None
        npoints = int(pl_arr.sum())
        resolved_layout, batch_shape = _infer_reduced_layout_and_shape(raw, norm_layout, npoints, "gridfill")
        spatial_shape: tuple[int, ...] = (npoints,)
    else:
        resolved_layout, nlat, nlon, batch_shape = _infer_2d_layout_and_shape(
            raw, norm_layout, lat, mask_preview, _expected_spatial, "gridfill"
        )
        spatial_shape = (nlat, nlon)

    geom = _resolve_grid_geometry(
        gridtype=gridtype,
        nlat=nlat,
        nlon=nlon,
        lat=lat,
        pl=pl,
        lat_order=lat_order,
    )
    ntrunc_val = _validate_method_geometry(norm_method, "auto", geom, ntrunc)

    work_c = _to_c_batch(
        raw,
        resolved_layout,
        spatial_shape,
        batch_shape,
        out_dtype,
        copy_if_alias=not inplace,
    )
    mask_c, shared_mask = _normalize_mask_array(
        mask,
        ma_mask,
        work_c,
        resolved_layout,
        spatial_shape,
        batch_shape,
        raw.shape,
        "mask",
    )

    eff_method = (
        _resolve_auto_method(mask_c, shared_mask, geom, for_transform=_for_transform)
        if norm_method == "auto"
        else norm_method
    )

    if work_c.shape[0] == 0:
        info = _aggregate_infos([], eff_method)
    elif eff_method == "spectral":
        core_use = _core if _core is not None else _create_sht_core(geom, rsphere_val)
        info = _spectral_fill_scalar_batch(
            work_c,
            mask_c,
            shared_mask,
            geom,
            rsphere_val,
            core_use,
            ntrunc_val if ntrunc_val is not None else geom.nlat - 1,
            sr,
            tol_val,
            250 if max_iter_val is None else max_iter_val,
            init_val,
            return_info,
        )
    else:
        info = _run_pde_or_poisson_scalar(
            work_c,
            mask_c,
            shared_mask,
            geom,
            method=eff_method,
            init_mode=init_mode,
            initial_value=init_val,
            tol_val=tol_val,
            max_iter_val=max_iter_val,
            relax_val=relax_val,
            length_scale_rad=length_scale_rad,
            blend_alpha=ba,
            blend_length=bl,
            return_info=return_info,
        )

    if inplace:
        _write_back_inplace(raw, work_c, resolved_layout, spatial_shape, batch_shape)
        result = data
    else:
        result = _restore_from_c_batch(work_c, resolved_layout, spatial_shape, batch_shape, out_dtype)
    return (result, info) if return_info else result


def _gridfill_vector_impl(
    u: FloatArray,
    v: FloatArray,
    *,
    mask: ArrayLike | None = None,
    mask_u: ArrayLike | None = None,
    mask_v: ArrayLike | None = None,
    gridtype: str = "regular",
    lat: FloatArray | None = None,
    pl: IntArray | None = None,
    rsphere: float = DEFAULT_EARTH_RADIUS,
    method: FillMethod = "auto",
    vector_mode: VectorMode = "auto",
    init: InitMode = "zonal_mean",
    initial_value: float = 0.0,
    tol: str | float = "auto",
    max_iter: str | int = "auto",
    relax: float | None = None,
    length_scale: float | None = None,
    blend_alpha: float = 0.5,
    blend_length: float = 0.05,
    ntrunc: int | None = None,
    spectral_reg: float = 1e-6,
    layout: LayoutMode = "auto",
    lat_order: LatOrderMode = "auto",
    precision: PrecisionMode = "auto",
    inplace: bool = False,
    return_info: bool = False,
    plan: GridFillPlan | None = None,
    _core: Any = None,
    _expected_spatial: tuple[int, int] | None = None,
    _for_transform: bool = False,
) -> tuple[FloatArray, FloatArray] | tuple[FloatArray, FloatArray, GridFillInfo]:
    """Internal vector gap-filling driver shared by standalone and instance methods."""
    if mask is not None and (mask_u is not None or mask_v is not None):
        raise ValidationError("Specify either 'mask' or 'mask_u'/'mask_v', not both")

    if plan is not None:
        checked_plan = _validate_plan_and_masks(plan, mask, mask_u=mask_u, mask_v=mask_v)
        return checked_plan.fill_uv(
            u,
            v,
            inplace=inplace,
            return_info=return_info,
            vector_mode=None if vector_mode == "auto" else vector_mode,
        )

    params = _validate_gridfill_params(
        method=method,
        init=init,
        initial_value=initial_value,
        rsphere=rsphere,
        tol=tol,
        max_iter=max_iter,
        relax=relax,
        length_scale=length_scale,
        blend_alpha=blend_alpha,
        blend_length=blend_length,
        spectral_reg=spectral_reg,
        layout=layout,
        lat_order=lat_order,
        precision=precision,
        vector_mode=vector_mode,
    )
    assert params.vector_mode is not None
    norm_method = params.method
    norm_vm = params.vector_mode
    eff_vm = norm_vm
    if eff_vm == "auto":
        if norm_method == "spectral":
            eff_vm = "spectral"
        elif norm_method == "poisson":
            eff_vm = "component"
        else:
            eff_vm = "cartesian"

    init_mode, init_val = params.init_mode, params.initial_value
    rsphere_val = params.rsphere
    tol_val = params.tol_val
    max_iter_val = params.max_iter_val
    relax_val = params.relax_val
    length_scale_rad = params.length_scale_rad
    ba = params.blend_alpha
    bl = params.blend_length
    sr = params.spectral_reg
    norm_layout = params.layout
    norm_precision = params.precision

    u_raw, u_ma_mask, _ = _extract_raw_and_ma_mask(u, inplace, norm_precision, "u")
    v_raw, v_ma_mask, _ = _extract_raw_and_ma_mask(v, inplace, norm_precision, "v")
    if u_raw.shape != v_raw.shape:
        raise ValidationError("u and v must have the same shape")
    if inplace and u_raw.dtype != v_raw.dtype:
        raise ValidationError(
            f"inplace=True requires matching dtypes for u and v, got {u_raw.dtype} and {v_raw.dtype}"
        )
    shared_out_dtype = u_raw.dtype if inplace else _resolve_public_real_dtype(norm_precision, u_raw, v_raw)

    mask_preview = None
    for candidate in (mask, mask_u, mask_v):
        if candidate is not None:
            mask_preview = np.asarray(candidate, dtype=bool)
            break

    if pl is not None or str(gridtype).lower() in ("reduced_gaussian", "reduced"):
        if pl is None:
            raise ValidationError("pl must be provided for reduced_gaussian grids")
        pl_arr = _validate_pl(pl)
        nlat = int(pl_arr.size)
        nlon = None
        npoints = int(pl_arr.sum())
        resolved_layout, batch_shape = _infer_reduced_layout_and_shape(
            u_raw, norm_layout, npoints, "gridfill_vector"
        )
        spatial_shape: tuple[int, ...] = (npoints,)
    else:
        resolved_layout, nlat, nlon, batch_shape = _infer_2d_layout_and_shape(
            u_raw, norm_layout, lat, mask_preview, _expected_spatial, "gridfill_vector"
        )
        spatial_shape = (nlat, nlon)

    geom = _resolve_grid_geometry(
        gridtype=gridtype,
        nlat=nlat,
        nlon=nlon,
        lat=lat,
        pl=pl,
        lat_order=lat_order,
    )
    ntrunc_val = _validate_method_geometry(norm_method, eff_vm, geom, ntrunc)

    u_c = _to_c_batch(
        u_raw,
        resolved_layout,
        spatial_shape,
        batch_shape,
        shared_out_dtype,
        copy_if_alias=not inplace,
    )
    v_c = _to_c_batch(
        v_raw,
        resolved_layout,
        spatial_shape,
        batch_shape,
        shared_out_dtype,
        copy_if_alias=not inplace,
    )

    mask_u_c, _ = _normalize_mask_array(
        mask if mask is not None else mask_u,
        u_ma_mask,
        u_c,
        resolved_layout,
        spatial_shape,
        batch_shape,
        u_raw.shape,
        "mask_u" if mask is None else "mask",
    )
    mask_v_c, _ = _normalize_mask_array(
        mask if mask is not None else mask_v,
        v_ma_mask,
        v_c,
        resolved_layout,
        spatial_shape,
        batch_shape,
        v_raw.shape,
        "mask_v" if mask is None else "mask",
    )
    union_mask_c = np.ascontiguousarray(mask_u_c | mask_v_c, dtype=bool)
    nt = u_c.shape[0]
    if nt == 0:
        shared_mask: np.ndarray | None = np.zeros(spatial_shape, dtype=bool)
    elif nt == 1:
        shared_mask = np.ascontiguousarray(union_mask_c[0], dtype=bool)
    else:
        first = union_mask_c[0]
        shared_mask = (
            np.ascontiguousarray(first, dtype=bool) if np.all(union_mask_c == first[None, ...]) else None
        )

    eff_method = (
        _resolve_auto_method(union_mask_c, shared_mask, geom, for_transform=_for_transform)
        if norm_method == "auto"
        else norm_method
    )

    if nt == 0:
        info = _aggregate_infos([], eff_method)
    elif eff_vm == "spectral":
        core_use = _core if _core is not None else _create_sht_core(geom, rsphere_val)
        info = _spectral_fill_vector_batch(
            u_c,
            v_c,
            union_mask_c,
            shared_mask,
            geom,
            rsphere_val,
            core_use,
            ntrunc_val if ntrunc_val is not None else geom.nlat - 1,
            sr,
            tol_val if eff_method == "spectral" else 1e-6,
            250 if max_iter_val is None else max_iter_val,
            init_val,
            return_info,
        )
    else:
        info = _run_pde_or_poisson_vector(
            u_c,
            v_c,
            union_mask_c,
            shared_mask,
            geom,
            method=eff_method,
            eff_vector_mode=eff_vm,
            init_mode=init_mode,
            initial_value=init_val,
            tol_val=tol_val,
            max_iter_val=max_iter_val,
            relax_val=relax_val,
            length_scale_rad=length_scale_rad,
            blend_alpha=ba,
            blend_length=bl,
            return_info=return_info,
        )

    if inplace:
        _write_back_inplace(u_raw, u_c, resolved_layout, spatial_shape, batch_shape)
        _write_back_inplace(v_raw, v_c, resolved_layout, spatial_shape, batch_shape)
        u_res, v_res = u, v
    else:
        u_res = _restore_from_c_batch(u_c, resolved_layout, spatial_shape, batch_shape, shared_out_dtype)
        v_res = _restore_from_c_batch(v_c, resolved_layout, spatial_shape, batch_shape, shared_out_dtype)

    return (u_res, v_res, info) if return_info else (u_res, v_res)


def gridfill(
    data: FloatArray,
    *,
    mask: ArrayLike | None = None,
    gridtype: str = "regular",
    lat: FloatArray | None = None,
    pl: IntArray | None = None,
    rsphere: float = DEFAULT_EARTH_RADIUS,
    method: FillMethod = "auto",
    init: InitMode = "zonal_mean",
    initial_value: float = 0.0,
    tol: str | float = "auto",
    max_iter: str | int = "auto",
    relax: float | None = None,
    length_scale: float | None = None,
    blend_alpha: float = 0.5,
    blend_length: float = 0.05,
    ntrunc: int | None = None,
    spectral_reg: float = 1e-6,
    layout: LayoutMode = "auto",
    lat_order: LatOrderMode = "auto",
    precision: PrecisionMode = "auto",
    inplace: bool = False,
    return_info: bool = False,
    plan: GridFillPlan | None = None,
    workers: int | None = None,
) -> FloatArray | tuple[FloatArray, GridFillInfo]:
    """Fill missing values in global scalar fields on regular, Gaussian, or reduced Gaussian grids."""
    with nullcontext() if workers is None else _set_workers(workers):
        return _gridfill_impl(
            data,
            mask=mask,
            gridtype=gridtype,
            lat=lat,
            pl=pl,
            rsphere=rsphere,
            method=method,
            init=init,
            initial_value=initial_value,
            tol=tol,
            max_iter=max_iter,
            relax=relax,
            length_scale=length_scale,
            blend_alpha=blend_alpha,
            blend_length=blend_length,
            ntrunc=ntrunc,
            spectral_reg=spectral_reg,
            layout=layout,
            lat_order=lat_order,
            precision=precision,
            inplace=inplace,
            return_info=return_info,
            plan=plan,
        )


def gridfill_vector(
    u: FloatArray,
    v: FloatArray,
    *,
    mask: ArrayLike | None = None,
    mask_u: ArrayLike | None = None,
    mask_v: ArrayLike | None = None,
    gridtype: str = "regular",
    lat: FloatArray | None = None,
    pl: IntArray | None = None,
    rsphere: float = DEFAULT_EARTH_RADIUS,
    method: FillMethod = "auto",
    vector_mode: VectorMode = "auto",
    init: InitMode = "zonal_mean",
    initial_value: float = 0.0,
    tol: str | float = "auto",
    max_iter: str | int = "auto",
    relax: float | None = None,
    length_scale: float | None = None,
    blend_alpha: float = 0.5,
    blend_length: float = 0.05,
    ntrunc: int | None = None,
    spectral_reg: float = 1e-6,
    layout: LayoutMode = "auto",
    lat_order: LatOrderMode = "auto",
    precision: PrecisionMode = "auto",
    inplace: bool = False,
    return_info: bool = False,
    plan: GridFillPlan | None = None,
    workers: int | None = None,
) -> tuple[FloatArray, FloatArray] | tuple[FloatArray, FloatArray, GridFillInfo]:
    """Fill missing values in paired vector wind fields ``(u, v)`` on the sphere.

    Uses union mask ``mask_u | mask_v`` when component masks differ. With
    ``vector_mode="auto"``, applies 3D Cartesian ``(Vx, Vy, Vz)`` tangent
    projection for PDE methods, native vector ``(vrt, div)`` ``CG-Sobolev``
    inpainting for ``method="spectral"``, and component-wise filling for
    ``method="poisson"``. Returns ``(u_filled, v_filled)`` or
    ``(u_filled, v_filled, GridFillInfo)`` when ``return_info=True``.
    """
    with nullcontext() if workers is None else _set_workers(workers):
        return _gridfill_vector_impl(
            u,
            v,
            mask=mask,
            mask_u=mask_u,
            mask_v=mask_v,
            gridtype=gridtype,
            lat=lat,
            pl=pl,
            rsphere=rsphere,
            method=method,
            vector_mode=vector_mode,
            init=init,
            initial_value=initial_value,
            tol=tol,
            max_iter=max_iter,
            relax=relax,
            length_scale=length_scale,
            blend_alpha=blend_alpha,
            blend_length=blend_length,
            ntrunc=ntrunc,
            spectral_reg=spectral_reg,
            layout=layout,
            lat_order=lat_order,
            precision=precision,
            inplace=inplace,
            return_info=return_info,
            plan=plan,
        )
