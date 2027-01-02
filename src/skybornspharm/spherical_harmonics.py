"""
Introduction
============

This module provides a Python interface to a Pure-Rust SPHEREPACK-compatible
spherical harmonic transform engine (`skybornspharm._spharm_rs`) oriented toward
working with atmospheric and oceanic general circulation model (GCM) data.

Usage
=====

>>> from skybornspharm import Spharmt, SpharmTransform
>>> x = Spharmt(144, 72, rsphere=8e6, gridtype="gaussian", legfunc="computed")
>>> t = SpharmTransform(144, 73)  # defaults to layout="c"

Class methods
=============
 - grdtospec: grid to spectral transform (spherical harmonic analysis).
 - spectogrd: spectral to grid transform (spherical harmonic synthesis).
 - getuv: compute u and v winds from spectral coefficients of vorticity
   and divergence.
 - getvrtdivspec: get spectral coefficients of vorticity and divergence
   from u and v winds.
 - getgrad: compute the vector gradient given spectral coefficients.
 - getpsichi: compute streamfunction and velocity potential from winds.
 - invlap / invlapspec: apply the inverse spherical Laplacian to spectra.
 - specsmooth: isotropic spectral smoothing.

Functions
=========
 - regrid: spectral re-gridding, with optional spectral smoothing and/or
   truncation.
 - invlap: standalone inverse spherical Laplacian on spectral coefficients.
 - gaussian_lats_wts: compute gaussian latitudes and weights.
 - getspecindx: compute indices of zonal wavenumber and degree
   for complex spherical harmonic coefficients.
 - legendre: compute associated legendre functions.
 - getgeodesicpts: computes the points on the surface of the sphere
   corresponding to a twenty-sided (icosahedral) geodesic.
 - specintrp: spectral interpolation to an arbitrary point on the sphere.
"""

from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import operator
import os
import threading
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from . import _spharm_rs

try:
    from skybornbackend._workers import (
        _WORKERS_VAR as _WORKERS_VAR,
        _register_worker_scope_hooks as _register_worker_scope_hooks,
        get_workers as get_workers,
        set_workers as set_workers,
    )
except ImportError:  # pragma: no cover - fallback when standalone backend lacks _workers
    _WORKERS_VAR: ContextVar[int | None] = ContextVar(  # type: ignore[no-redef]
        "skyborn_workers", default=None
    )
    _HOOK_LOCK = threading.Lock()
    _SCOPE_HOOKS: list[tuple[Callable[[], None], Callable[[], None]]] = []
    _ACTIVE_DEPTH = 0

    def _register_worker_scope_hooks(
        on_enter: Callable[[], None], on_exit: Callable[[], None]
    ) -> None:
        with _HOOK_LOCK:
            pair = (on_enter, on_exit)
            if pair in _SCOPE_HOOKS:
                return
            _SCOPE_HOOKS.append(pair)
            for _ in range(_ACTIVE_DEPTH):
                on_enter()

    def get_workers() -> int:
        val = _WORKERS_VAR.get()
        if val is not None:
            return val
        default_threads = getattr(_spharm_rs, "_default_rayon_threads", None)
        if callable(default_threads):
            return int(default_threads())
        return max(1, os.cpu_count() or 1)

    @contextmanager
    def set_workers(n: int | None) -> Iterator[int]:
        global _ACTIVE_DEPTH
        if n is None:
            target: int | None = None
        elif isinstance(n, bool):
            raise ValueError("workers must be a positive integer or None, not bool")
        else:
            idx = operator.index(n)
            if idx <= 0:
                raise ValueError(f"workers must be >= 1, got {idx}")
            target = idx
        token = _WORKERS_VAR.set(target)
        entered = False
        try:
            if target is not None:
                with _HOOK_LOCK:
                    _ACTIVE_DEPTH += 1
                    entered = True
                    for on_enter, _ in _SCOPE_HOOKS:
                        on_enter()
            yield get_workers()
        finally:
            if entered:
                with _HOOK_LOCK:
                    _ACTIVE_DEPTH = max(0, _ACTIVE_DEPTH - 1)
                    for _, on_exit in reversed(_SCOPE_HOOKS):
                        on_exit()
            _WORKERS_VAR.reset(token)


_set_workers = set_workers

__all__ = [
    "Spharmt",
    "SpharmTransform",
    "SpherepackError",
    "ValidationError",
    "regrid",
    "lap",
    "invlap",
    "gaussian_lats_wts",
    "getspecindx",
    "getgeodesicpts",
    "legendre",
    "specintrp",
]

# Type aliases for better readability
GridType = Literal["regular", "gaussian"]
LegendreFunc = Literal["stored", "computed"]
PrecisionMode = Literal["auto", "single", "float32", "double", "float64"]
LayoutMode = Literal["legacy", "c", "auto"]
LatOrderMode = Literal["north_to_south", "south_to_north", "N2S", "S2N", "auto"]
MissingPolicy = Literal["ignore", "error", "fill"]
FloatArray = NDArray[np.floating]
ComplexArray = NDArray[np.complexfloating]
IntArray = NDArray[np.integer]

# Read-only instance variables that cannot be rebound or unbound.
_private_vars = (
    "nlon",
    "nlat",
    "gridtype",
    "legfunc",
    "max_ntrunc",
    "rsphere",
    "precision",
    "layout",
    "lat_order",
    "south_to_north",
    "missing_policy",
)

# Constants for better code clarity
DEFAULT_EARTH_RADIUS = 6.3712e6
MIN_NLON = 4
MIN_NLAT = 3
MAX_NLON = 65_536
MAX_NLAT = 32_768
MAX_GRID_POINTS = 268_435_456
DEGREES_TO_RADIANS = math.pi / 180.0
RADIANS_TO_DEGREES = 180.0 / math.pi
_DTYPE_F32 = np.dtype(np.float32)
_DTYPE_F64 = np.dtype(np.float64)
_DTYPE_C64 = np.dtype(np.complex64)
_DTYPE_C128 = np.dtype(np.complex128)

PRECISION_ALIASES = {
    "auto": "auto",
    "single": "single",
    "float32": "single",
    "double": "double",
    "float64": "double",
}
LAYOUT_ALIASES = {
    "legacy": "legacy",
    "c": "c",
    "auto": "auto",
}
LAT_ORDER_ALIASES = {
    "north_to_south": "north_to_south",
    "n2s": "north_to_south",
    "south_to_north": "south_to_north",
    "s2n": "south_to_north",
    "auto": "auto",
}


class SpherepackError(Exception):
    """Custom exception for SPHEREPACK / spherical harmonic backend errors."""

    pass


class ValidationError(ValueError):
    """Custom exception for input validation errors."""

    pass


def _validate_precision(precision: str) -> str:
    """Validate and normalize the requested public-output precision mode."""
    normalized = PRECISION_ALIASES.get(precision) if type(precision) is str else None
    if normalized is None:
        normalized = PRECISION_ALIASES.get(str(precision).lower())
    if normalized is None:
        raise ValidationError(
            'precision must be "auto", "single", "float32", "double", or "float64", '
            f'got "{precision}"'
        )
    return normalized


def _validate_layout(layout: str) -> str:
    """Validate and normalize the array layout mode."""
    normalized = LAYOUT_ALIASES.get(layout) if type(layout) is str else None
    if normalized is None:
        normalized = LAYOUT_ALIASES.get(str(layout).lower())
    if normalized is None:
        raise ValidationError(
            f'layout must be "legacy", "c", or "auto", got "{layout}"'
        )
    return normalized


def _validate_lat_order(lat_order: str) -> str:
    """Validate and normalize the latitude ordering mode."""
    normalized = LAT_ORDER_ALIASES.get(lat_order) if type(lat_order) is str else None
    if normalized is None:
        normalized = LAT_ORDER_ALIASES.get(str(lat_order).lower())
    if normalized is None:
        raise ValidationError(
            'lat_order must be "north_to_south", "south_to_north", '
            f'"N2S", "S2N", or "auto", got "{lat_order}"'
        )
    return normalized


_MISSING_POLICIES = ("ignore", "error", "fill")


def _validate_missing_policy(missing_policy: str) -> MissingPolicy:
    """Validate and normalize missing-value handling policy."""
    normalized = (
        missing_policy.lower()
        if type(missing_policy) is str
        else str(missing_policy).lower()
    )
    if normalized not in _MISSING_POLICIES:
        raise ValidationError(
            f'missing_policy must be "ignore", "error", or "fill", got "{missing_policy}"'
        )
    return cast(MissingPolicy, normalized)


def _validate_gridfill_kwargs(
    gridfill_kwargs: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Validate optional gridfill keyword mapping."""
    if gridfill_kwargs is None:
        return None
    if not isinstance(gridfill_kwargs, Mapping):
        raise ValidationError(
            f"gridfill_kwargs must be a mapping or None, got {type(gridfill_kwargs).__name__}"
        )
    return dict(gridfill_kwargs)


def _has_missing_or_nonfinite(data: Any) -> bool:
    """Return True if array has masked entries or non-finite numeric values."""
    if np.ma.isMaskedArray(data) and np.ma.is_masked(data):
        return True
    arr = (
        data.data
        if np.ma.isMaskedArray(data)
        else (data if type(data) is np.ndarray else np.asarray(data))
    )
    if not np.issubdtype(arr.dtype, np.number):
        return False
    return not bool(np.isfinite(arr).all())


def _merge_gridfill_kwargs(
    instance_kwargs: dict[str, Any] | None,
    call_kwargs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Merge instance and per-call gridfill keyword arguments safely."""
    merged: dict[str, Any] = {}
    if instance_kwargs:
        merged.update(instance_kwargs)
    if call_kwargs is not None:
        validated = _validate_gridfill_kwargs(call_kwargs)
        if validated:
            merged.update(validated)
    if merged.get("return_info", False):
        raise ValidationError(
            "gridfill_kwargs cannot set return_info=True inside transform methods"
        )
    merged["inplace"] = False
    merged["return_info"] = False
    return merged


def _gridfill_module():
    """Lazily import the `.gridfill` submodule (avoiding package attribute shadowing)."""
    import importlib

    return importlib.import_module(".gridfill", __package__)


def _apply_lap_operator_shared(
    obj: Any,
    dataspec: ComplexArray,
    backend_fn: Callable[..., Any],
    backend_op_name: str,
    operation_name: str,
) -> ComplexArray:
    """Apply a spherical Laplacian or inverse Laplacian to a scalar spectrum."""
    resolved_layout, nt, _, spec_2d, batch_shape = obj._prepare_spectral_input(
        dataspec, operation_name
    )
    if nt == 0:
        return obj._restore_spectral_output(spec_2d, resolved_layout, batch_shape)
    out_2d = _call_backend(
        backend_fn,
        spec_2d,
        obj.rsphere,
        operation_name=backend_op_name,
    )
    return obj._restore_spectral_output(out_2d, resolved_layout, batch_shape)


def _preprocess_scalar_missing_shared(
    obj: Any,
    datagrid: FloatArray,
    operation_name: str,
    missing_policy: MissingPolicy | None = None,
    gridfill_kwargs: Mapping[str, Any] | None = None,
) -> FloatArray:
    """Apply instance/per-call missing_policy to scalar grid data."""
    policy = (
        getattr(obj, "missing_policy", "ignore")
        if missing_policy is None
        else _validate_missing_policy(missing_policy)
    )
    if policy == "ignore":
        return datagrid
    if policy == "error":
        if _has_missing_or_nonfinite(datagrid):
            raise ValidationError(
                f"{operation_name} encountered masked or non-finite values with missing_policy='error'; "
                "pass missing_policy='fill' to auto-fill gaps"
            )
        return datagrid
    merged = _merge_gridfill_kwargs(
        getattr(obj, "gridfill_kwargs", None), gridfill_kwargs
    )
    if merged.get("mask") is None and not _has_missing_or_nonfinite(datagrid):
        return datagrid
    if "method" not in merged:
        merged["_for_transform"] = True
    return obj.fill_missing(datagrid, **merged)


def _preprocess_uv_missing_shared(
    obj: Any,
    ugrid: FloatArray,
    vgrid: FloatArray,
    operation_name: str,
    missing_policy: MissingPolicy | None = None,
    gridfill_kwargs: Mapping[str, Any] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Apply instance/per-call missing_policy to paired vector winds."""
    policy = (
        getattr(obj, "missing_policy", "ignore")
        if missing_policy is None
        else _validate_missing_policy(missing_policy)
    )
    if policy == "ignore":
        return ugrid, vgrid
    if policy == "error":
        if _has_missing_or_nonfinite(ugrid) or _has_missing_or_nonfinite(vgrid):
            raise ValidationError(
                f"{operation_name} encountered masked or non-finite values with missing_policy='error'; "
                "pass missing_policy='fill' to auto-fill gaps"
            )
        return ugrid, vgrid
    merged = _merge_gridfill_kwargs(
        getattr(obj, "gridfill_kwargs", None), gridfill_kwargs
    )
    has_explicit_mask = (
        merged.get("mask") is not None
        or merged.get("mask_u") is not None
        or merged.get("mask_v") is not None
    )
    if (
        not has_explicit_mask
        and not _has_missing_or_nonfinite(ugrid)
        and not _has_missing_or_nonfinite(vgrid)
    ):
        return ugrid, vgrid
    if "method" not in merged:
        merged["_for_transform"] = True
    return obj.fill_missing_uv(ugrid, vgrid, **merged)


def _resolve_lat_order(
    nlat: int, lat_order: str, lat: FloatArray | None
) -> tuple[str, bool]:
    """Validate optional latitude coordinates and resolve south-to-north flag."""
    normalized_order = _validate_lat_order(lat_order)
    if lat is None:
        return normalized_order, normalized_order == "south_to_north"

    lat_arr = np.asarray(lat, dtype=np.float64)
    if lat_arr.ndim != 1 or lat_arr.size != nlat:
        raise ValidationError(
            f"lat must be rank 1 with length {nlat}, got shape {lat_arr.shape}"
        )
    if not np.isfinite(lat_arr).all():
        raise ValidationError("lat must contain only finite values")

    diffs = np.diff(lat_arr)
    is_increasing = bool(np.all(diffs > 0.0))
    is_decreasing = bool(np.all(diffs < 0.0))
    if not (is_increasing or is_decreasing):
        raise ValidationError("lat must be strictly monotonic")

    detected_s2n = bool(lat_arr[0] < lat_arr[-1])
    if normalized_order == "north_to_south" and detected_s2n:
        raise ValidationError(
            'lat increases south-to-north but lat_order="north_to_south" was specified'
        )
    if normalized_order == "south_to_north" and not detected_s2n:
        raise ValidationError(
            'lat decreases north-to-south but lat_order="south_to_north" was specified'
        )
    return normalized_order, detected_s2n


def _input_public_real_dtype(array: np.ndarray) -> np.dtype:
    """Map an input array dtype to the matching public real dtype."""
    arr = array if type(array) is np.ndarray else np.asarray(array)
    dtype = arr.dtype
    if dtype == _DTYPE_F32 or dtype == _DTYPE_C64:
        return _DTYPE_F32
    return _DTYPE_F64


def _resolve_public_real_dtype(precision: str, *arrays: np.ndarray) -> np.dtype:
    """Resolve the public real dtype given precision policy and input arrays."""
    if precision == "single":
        return _DTYPE_F32
    if precision == "double":
        return _DTYPE_F64

    for array in arrays:
        arr = array if type(array) is np.ndarray else np.asarray(array)
        dtype = arr.dtype
        if dtype != _DTYPE_F32 and dtype != _DTYPE_C64:
            return _DTYPE_F64
    return _DTYPE_F32


def _resolve_public_complex_dtype(precision: str, *arrays: np.ndarray) -> np.dtype:
    """Resolve the public complex dtype given precision policy and input arrays."""
    return (
        _DTYPE_C128
        if _resolve_public_real_dtype(precision, *arrays) == _DTYPE_F64
        else _DTYPE_C64
    )


def _infer_ntrunc_from_spec_size(
    size: int, max_ntrunc: int, check_bounds: bool = True
) -> int | None:
    """Infer triangular truncation ntrunc from a 1D spectral length, or None."""
    if size < 1:
        return None
    ntrunc = int(-1.5 + 0.5 * math.sqrt(9.0 - 8.0 * (1.0 - size)))
    if (ntrunc + 1) * (ntrunc + 2) // 2 != size:
        return None
    if check_bounds and ntrunc > max_ntrunc:
        return None
    return ntrunc


def _resolve_spectral_layout(
    data: np.ndarray, layout: str, max_ntrunc: int, operation_name: str
) -> tuple[str, int, tuple[int, ...]]:
    """Resolve spectral axis position ('c' vs 'legacy'), ntrunc, and batch shape."""
    if data.ndim < 1:
        raise ValidationError(
            f"{operation_name} needs at least a rank 1 array, got rank {data.ndim}"
        )

    if data.ndim == 1:
        size = data.shape[0]
        ntrunc_unbounded = _infer_ntrunc_from_spec_size(
            size, max_ntrunc, check_bounds=False
        )
        if ntrunc_unbounded is None:
            raise ValidationError(
                f"{operation_name} got invalid triangular spectral size {size}"
            )
        if ntrunc_unbounded > max_ntrunc:
            raise ValidationError(
                f"ntrunc too large - can be max of {max_ntrunc}, got {ntrunc_unbounded}"
            )
        return "c", ntrunc_unbounded, ()

    if layout == "c":
        size = data.shape[-1]
        ntrunc_unbounded = _infer_ntrunc_from_spec_size(
            size, max_ntrunc, check_bounds=False
        )
        if ntrunc_unbounded is None:
            raise ValidationError(
                f"{operation_name} got invalid triangular spectral size {size}"
            )
        if ntrunc_unbounded > max_ntrunc:
            raise ValidationError(
                f"ntrunc too large - can be max of {max_ntrunc}, got {ntrunc_unbounded}"
            )
        return "c", ntrunc_unbounded, tuple(data.shape[:-1])

    if layout == "legacy":
        size = data.shape[0]
        ntrunc_unbounded = _infer_ntrunc_from_spec_size(
            size, max_ntrunc, check_bounds=False
        )
        if ntrunc_unbounded is None:
            raise ValidationError(
                f"{operation_name} got invalid triangular spectral size {size}"
            )
        if ntrunc_unbounded > max_ntrunc:
            raise ValidationError(
                f"ntrunc too large - can be max of {max_ntrunc}, got {ntrunc_unbounded}"
            )
        return "legacy", ntrunc_unbounded, tuple(data.shape[1:])

    # layout == "auto"
    t_last = _infer_ntrunc_from_spec_size(data.shape[-1], max_ntrunc)
    t_first = _infer_ntrunc_from_spec_size(data.shape[0], max_ntrunc)

    if t_last is not None and t_first is None:
        return "c", t_last, tuple(data.shape[:-1])
    if t_first is not None and t_last is None:
        return "legacy", t_first, tuple(data.shape[1:])
    if t_first is not None and t_last is not None:
        if data.flags.f_contiguous and not data.flags.c_contiguous:
            return "legacy", t_first, tuple(data.shape[1:])
        if t_first == max_ntrunc and t_last != max_ntrunc:
            return "legacy", t_first, tuple(data.shape[1:])
        if t_last == max_ntrunc and t_first != max_ntrunc:
            return "c", t_last, tuple(data.shape[:-1])
        if data.shape[-1] >= data.shape[0]:
            return "c", t_last, tuple(data.shape[:-1])
        return "legacy", t_first, tuple(data.shape[1:])

    # Neither end is valid within bounds; provide informative error message.
    for size in (data.shape[0], data.shape[-1]):
        unbounded = _infer_ntrunc_from_spec_size(size, max_ntrunc, check_bounds=False)
        if unbounded is not None and unbounded > max_ntrunc:
            raise ValidationError(
                f"ntrunc too large - can be max of {max_ntrunc}, got {unbounded}"
            )
    raise ValidationError(
        f"{operation_name} got invalid triangular spectral shape {data.shape}"
    )


def _restore_spectral_nd(
    spec_2d: ComplexArray,
    resolved_layout: str,
    batch_shape: tuple[int, ...],
    output_dtype: np.dtype | None = None,
) -> ComplexArray:
    """Restore (nt, nmdim) spectral coefficients to caller's shape and dtype."""
    array = np.asarray(spec_2d)
    if output_dtype is not None and array.dtype != np.dtype(output_dtype):
        array = array.astype(np.dtype(output_dtype), copy=False)
    if not batch_shape:
        return array[0]
    if resolved_layout == "c":
        return array.reshape(batch_shape + (array.shape[1],))
    return np.moveaxis(array, 0, -1).reshape((array.shape[1],) + batch_shape)


def _prepare_spectral_2d(
    data: ComplexArray,
    layout: str,
    max_ntrunc: int,
    precision: str,
    operation_name: str,
    target_dtype: np.dtype | None = None,
) -> tuple[str, int, int, ComplexArray, tuple[int, ...]]:
    """Validate and normalize spectral input to C-contiguous (nt, nmdim)."""
    arr = data if type(data) is np.ndarray else np.asarray(data)
    resolved_layout, ntrunc, batch_shape = _resolve_spectral_layout(
        arr, layout, max_ntrunc, operation_name
    )
    compute_dtype = (
        _resolve_public_complex_dtype(precision, arr)
        if target_dtype is None
        else (
            target_dtype if type(target_dtype) is np.dtype else np.dtype(target_dtype)
        )
    )
    nt = 1 if not batch_shape else math.prod(batch_shape)

    if arr.ndim == 1:
        reshaped = arr.reshape(1, arr.shape[0])
        c_2d = (
            reshaped
            if reshaped.dtype == compute_dtype and reshaped.flags.c_contiguous
            else np.ascontiguousarray(reshaped, dtype=compute_dtype)
        )
    elif resolved_layout == "c":
        reshaped = arr.reshape(nt, arr.shape[-1])
        c_2d = (
            reshaped
            if reshaped.dtype == compute_dtype and reshaped.flags.c_contiguous
            else np.ascontiguousarray(reshaped, dtype=compute_dtype)
        )
    else:
        c_2d = np.ascontiguousarray(
            np.moveaxis(arr.reshape(arr.shape[0], nt), 0, -1),
            dtype=compute_dtype,
        )

    return resolved_layout, nt, ntrunc, c_2d, batch_shape


def _prepare_paired_spectral_2d(
    spec_a: ComplexArray,
    spec_b: ComplexArray,
    prepare_single: Callable[
        [ComplexArray, str, np.dtype | None],
        tuple[str, int, int, ComplexArray, tuple[int, ...]],
    ],
    precision: str,
    operation_name: str,
) -> tuple[str, int, int, ComplexArray, ComplexArray, tuple[int, ...]]:
    """Validate and normalize paired spectra with shared compute dtype."""
    a_arr = spec_a if type(spec_a) is np.ndarray else np.asarray(spec_a)
    b_arr = spec_b if type(spec_b) is np.ndarray else np.asarray(spec_b)
    if a_arr.shape != b_arr.shape:
        raise ValidationError("paired spectra must have the same shape")

    compute_dtype = _resolve_public_complex_dtype(precision, a_arr, b_arr)
    layout_a, nt_a, ntrunc_a, a_2d, batch_a = prepare_single(
        a_arr, operation_name, compute_dtype
    )
    layout_b, nt_b, ntrunc_b, b_2d, batch_b = prepare_single(
        b_arr, operation_name, compute_dtype
    )
    if (
        layout_a != layout_b
        or nt_a != nt_b
        or ntrunc_a != ntrunc_b
        or batch_a != batch_b
    ):
        raise ValidationError("paired spectra must have consistent dimensions")
    return layout_a, nt_a, ntrunc_a, a_2d, b_2d, batch_a


def _call_backend(
    func: Callable[..., Any], *args: Any, operation_name: str, **kwargs: Any
) -> Any:
    """Invoke a Rust backend function, wrapping unexpected errors as SpherepackError."""
    try:
        return func(*args, **kwargs)
    except (SpherepackError, ValidationError, MemoryError, OverflowError):
        raise
    except Exception as exc:
        raise SpherepackError(f"{operation_name} failed: {exc}") from exc


class _TransformCommonMixin:
    """Shared Laplacian, missing-data, and gridfill wrappers for transform classes."""

    gridtype: str
    rsphere: float
    layout: str
    south_to_north: bool
    precision: str
    _core: Any

    def _gridfill_pl(self) -> Any | None:
        return None

    def _gridfill_expected_spatial(self) -> tuple[int, int] | None:
        return None

    def _gridfill_plan_mask_shape(self) -> tuple[int, ...]:
        raise NotImplementedError

    def _apply_lap_operator(
        self,
        dataspec: ComplexArray,
        backend_fn: Callable[..., Any],
        backend_op_name: str,
        operation_name: str,
    ) -> ComplexArray:
        """Apply a spherical Laplacian or inverse Laplacian to a scalar spectrum."""
        return _apply_lap_operator_shared(
            self, dataspec, backend_fn, backend_op_name, operation_name
        )

    def _invlapspec(
        self, dataspec: ComplexArray, operation_name: str = "_invlapspec"
    ) -> ComplexArray:
        """Apply the inverse Laplacian to a scalar spectrum and preserve shape."""
        return self._apply_lap_operator(
            dataspec, _spharm_rs.invlap, "invlap", operation_name
        )

    def _lapspec(
        self, dataspec: ComplexArray, operation_name: str = "_lapspec"
    ) -> ComplexArray:
        """Apply the forward Laplacian to a scalar spectrum and preserve shape."""
        return self._apply_lap_operator(dataspec, _spharm_rs.lap, "lap", operation_name)

    def invlapspec(self, dataspec: ComplexArray) -> ComplexArray:
        """Apply the inverse spherical Laplacian to spectral coefficients."""
        return self._invlapspec(dataspec, "invlapspec")

    def invlap(self, dataspec: ComplexArray) -> ComplexArray:
        """Apply the inverse spherical Laplacian to spectral coefficients."""
        return self._invlapspec(dataspec, "invlap")

    def lapspec(self, dataspec: ComplexArray) -> ComplexArray:
        """Apply the forward spherical Laplacian to spectral coefficients."""
        return self._lapspec(dataspec, "lapspec")

    def lap(self, dataspec: ComplexArray) -> ComplexArray:
        """Apply the forward spherical Laplacian to spectral coefficients."""
        return self._lapspec(dataspec, "lap")

    def _preprocess_scalar_missing(
        self,
        datagrid: FloatArray,
        operation_name: str,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> FloatArray:
        """Apply instance/per-call missing_policy to scalar grid data."""
        return _preprocess_scalar_missing_shared(
            self, datagrid, operation_name, missing_policy, gridfill_kwargs
        )

    def _preprocess_uv_missing(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        operation_name: str,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Apply instance/per-call missing_policy to paired vector winds."""
        return _preprocess_uv_missing_shared(
            self, ugrid, vgrid, operation_name, missing_policy, gridfill_kwargs
        )

    def fill_missing(
        self,
        data: FloatArray,
        *,
        mask: Any | None = None,
        method: str = "auto",
        init: str = "zonal_mean",
        initial_value: float = 0.0,
        tol: str | float = "auto",
        max_iter: str | int = "auto",
        relax: float | None = None,
        length_scale: float | None = None,
        blend_alpha: float = 0.5,
        blend_length: float = 0.05,
        ntrunc: int | None = None,
        spectral_reg: float = 1e-6,
        inplace: bool = False,
        return_info: bool = False,
        plan: Any | None = None,
        _for_transform: bool = False,
    ) -> Any:
        """Fill missing values in a scalar field on this transform's grid."""
        gf = _gridfill_module()
        lat_ord = "south_to_north" if self.south_to_north else "north_to_south"
        return gf._gridfill_impl(
            data,
            mask=mask,
            gridtype=self.gridtype,
            pl=self._gridfill_pl(),
            rsphere=self.rsphere,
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
            layout=self.layout,
            lat_order=lat_ord,
            precision=self.precision,
            inplace=inplace,
            return_info=return_info,
            plan=plan,
            _core=self._core,
            _expected_spatial=self._gridfill_expected_spatial(),
            _for_transform=_for_transform,
        )

    def fill_missing_uv(
        self,
        u: FloatArray,
        v: FloatArray,
        *,
        mask: Any | None = None,
        mask_u: Any | None = None,
        mask_v: Any | None = None,
        method: str = "auto",
        vector_mode: str = "auto",
        init: str = "zonal_mean",
        initial_value: float = 0.0,
        tol: str | float = "auto",
        max_iter: str | int = "auto",
        relax: float | None = None,
        length_scale: float | None = None,
        blend_alpha: float = 0.5,
        blend_length: float = 0.05,
        ntrunc: int | None = None,
        spectral_reg: float = 1e-6,
        inplace: bool = False,
        return_info: bool = False,
        plan: Any | None = None,
        _for_transform: bool = False,
    ) -> Any:
        """Fill missing values in paired vector winds ``(u, v)`` on this transform's grid."""
        gf = _gridfill_module()
        lat_ord = "south_to_north" if self.south_to_north else "north_to_south"
        return gf._gridfill_vector_impl(
            u,
            v,
            mask=mask,
            mask_u=mask_u,
            mask_v=mask_v,
            gridtype=self.gridtype,
            pl=self._gridfill_pl(),
            rsphere=self.rsphere,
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
            layout=self.layout,
            lat_order=lat_ord,
            precision=self.precision,
            inplace=inplace,
            return_info=return_info,
            plan=plan,
            _core=self._core,
            _expected_spatial=self._gridfill_expected_spatial(),
            _for_transform=_for_transform,
        )

    def gridfill_plan(
        self,
        mask: Any,
        *,
        method: str = "auto",
        init: str = "zonal_mean",
        initial_value: float = 0.0,
        tol: str | float = "auto",
        max_iter: str | int = "auto",
        relax: float | None = None,
        length_scale: float | None = None,
        blend_alpha: float = 0.5,
        blend_length: float = 0.05,
        ntrunc: int | None = None,
        spectral_reg: float = 1e-6,
        vector_mode: str = "auto",
    ) -> Any:
        """Build a reusable `GridFillPlan` bound to this transform's grid and SHT core."""
        mask_arr = np.asarray(mask, dtype=bool)
        expected_shape = self._gridfill_plan_mask_shape()
        if mask_arr.shape != expected_shape:
            raise ValidationError(
                f"gridfill_plan mask must have shape {expected_shape}, got {mask_arr.shape}"
            )
        gf = _gridfill_module()
        lat_ord = "south_to_north" if self.south_to_north else "north_to_south"
        return gf.GridFillPlan(
            mask_arr,
            gridtype=self.gridtype,
            pl=self._gridfill_pl(),
            rsphere=self.rsphere,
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
            layout=self.layout,
            lat_order=lat_ord,
            precision=self.precision,
            vector_mode=vector_mode,
            _core=self._core,
        )


class Spharmt(_TransformCommonMixin):
    """
    Spherical harmonic transform class backed by the Pure-Rust `_spharm_rs` engine.

    Attributes:
        nlat: Number of latitudes (read-only after initialization)
        nlon: Number of longitudes (read-only after initialization)
        rsphere: Sphere radius in meters (read-only after initialization)
        gridtype: Grid type - 'regular' or 'gaussian' (read-only after initialization)
        legfunc: Legendre function handling - 'stored' or 'computed' (read-only after initialization)
        max_ntrunc: Maximum spectral truncation degree permitted (read-only after initialization)
        precision: Public output precision mode - 'auto', 'single', or 'double'
        layout: Array layout mode - 'legacy', 'c', or 'auto'
        lat_order: Latitude ordering mode - 'north_to_south', 'south_to_north', or 'auto'
        south_to_north: Resolved boolean indicating south-to-north input/output latitude order
    """

    def __init__(
        self,
        nlon: int,
        nlat: int,
        rsphere: float = DEFAULT_EARTH_RADIUS,
        gridtype: GridType = "regular",
        legfunc: LegendreFunc = "stored",
        precision: PrecisionMode = "auto",
        layout: LayoutMode = "auto",
        lat_order: LatOrderMode = "auto",
        lat: FloatArray | None = None,
        missing_policy: MissingPolicy = "error",
        gridfill_kwargs: Mapping[str, Any] | None = None,
        max_ntrunc: int | None = None,
    ) -> None:
        """
        Create a Spharmt class instance.

        Args:
            nlon: Number of longitudes (must be >= 4)
            nlat: Number of latitudes (must be >= 3)
            rsphere: Sphere radius in meters (default: Earth radius)
            gridtype: Grid type - 'regular' or 'gaussian'
            legfunc: Legendre function handling - 'stored' or 'computed'
            precision: Public output precision mode. 'auto' preserves input
                float32/float64 precision natively, 'single' returns float32/complex64,
                and 'double' returns float64/complex128.
            layout: Array axis ordering - 'legacy' for (lat, lon, ...),
                'c' for (..., lat, lon), or 'auto' to infer from shape.
            lat_order: Latitude coordinate direction - 'north_to_south'/'N2S',
                'south_to_north'/'S2N', or 'auto'.
            lat: Optional 1D latitude array of length nlat used to auto-detect
                south-to-north ordering without reversing the caller's array.
            missing_policy: Default missing/non-finite handling on analysis
                methods: 'error' (default, fail fast on missing/non-finite data),
                'fill' (auto-fill via `gridfill` before transform), or
                'ignore' (zero-scan fast path).
            gridfill_kwargs: Optional default keyword arguments passed to
                `gridfill` / `gridfill_vector` when `missing_policy='fill'`.
            max_ntrunc: Optional maximum spherical harmonic truncation degree
                (0 <= max_ntrunc <= nlat - 1). Defaults to nlat - 1.

        Raises:
            ValidationError: If input parameters are invalid
            SpherepackError: If Rust engine initialization fails
        """
        self._validate_inputs(nlon, nlat, rsphere, gridtype, legfunc)

        self.nlon = int(nlon)
        self.nlat = int(nlat)
        self.rsphere = float(rsphere)
        self.gridtype = gridtype
        self.legfunc = legfunc
        self.max_ntrunc = self._validate_max_ntrunc(self.nlat, max_ntrunc)
        self.precision = self._validate_precision(precision)
        self.layout = _validate_layout(layout)
        self.lat_order, self.south_to_north = _resolve_lat_order(
            self.nlat, lat_order, lat
        )
        self.missing_policy = _validate_missing_policy(missing_policy)
        self.gridfill_kwargs = _validate_gridfill_kwargs(gridfill_kwargs)

        self._core = _call_backend(
            _spharm_rs.RustSpharmCore,
            self.nlon,
            self.nlat,
            self.rsphere,
            self.gridtype,
            self.legfunc,
            max_ntrunc=self.max_ntrunc,
            operation_name="RustSpharmCore initialization",
        )

    def _validate_inputs(
        self, nlon: int, nlat: int, rsphere: float, gridtype: str, legfunc: str
    ) -> None:
        """Validate all constructor parameters with descriptive error messages."""
        validators = [
            (
                math.isfinite(rsphere) and rsphere > 0.0,
                f"rsphere must be positive and finite, got {rsphere}",
            ),
            (nlon >= MIN_NLON, f"nlon must be >= {MIN_NLON}, got {nlon}"),
            (nlon <= MAX_NLON, f"nlon must be <= {MAX_NLON}, got {nlon}"),
            (nlat >= MIN_NLAT, f"nlat must be >= {MIN_NLAT}, got {nlat}"),
            (nlat <= MAX_NLAT, f"nlat must be <= {MAX_NLAT}, got {nlat}"),
            (
                gridtype in ("regular", "gaussian"),
                f'gridtype must be "regular" or "gaussian", got "{gridtype}"',
            ),
            (
                legfunc in ("stored", "computed"),
                f'legfunc must be "stored" or "computed", got "{legfunc}"',
            ),
        ]

        for condition, error_msg in validators:
            if not condition:
                raise ValidationError(error_msg)

        plane = int(nlat) * int(nlon)
        if plane > MAX_GRID_POINTS:
            raise ValidationError(
                f"grid size nlat * nlon ({plane}) must be <= {MAX_GRID_POINTS} "
                f"(nlat={nlat}, nlon={nlon})"
            )

    @staticmethod
    def _validate_max_ntrunc(nlat: int, max_ntrunc: int | None) -> int:
        """Validate optional maximum truncation degree against grid resolution."""
        if max_ntrunc is None:
            return nlat - 1
        if isinstance(max_ntrunc, bool) or not isinstance(
            max_ntrunc, (int, np.integer)
        ):
            raise ValidationError(
                f"max_ntrunc must be an integer or None, got {type(max_ntrunc).__name__}"
            )
        val = int(max_ntrunc)
        if val < 0 or val > nlat - 1:
            raise ValidationError(
                f"max_ntrunc must be between 0 and {nlat - 1}, got {val}"
            )
        return val

    @staticmethod
    def _validate_precision(precision: str) -> str:
        """Validate the requested public-output precision mode."""
        return _validate_precision(precision)

    @staticmethod
    def _input_public_real_dtype(array: np.ndarray) -> np.dtype:
        """Map an input array dtype to the matching public real dtype."""
        return _input_public_real_dtype(array)

    def _public_real_dtype(self, *arrays: np.ndarray) -> np.dtype:
        """Resolve the public real output dtype for this instance."""
        return _resolve_public_real_dtype(getattr(self, "precision", "auto"), *arrays)

    def _public_complex_dtype(self, *arrays: np.ndarray) -> np.dtype:
        """Resolve the public complex output dtype for this instance."""
        return _resolve_public_complex_dtype(
            getattr(self, "precision", "auto"), *arrays
        )

    def __setattr__(self, key: str, val: Any) -> None:
        """Prevent modification of read-only instance variables."""
        if key in self.__dict__ and key in _private_vars:
            raise AttributeError(f"Attempt to rebind read-only instance variable {key}")
        self.__dict__[key] = val

    def __delattr__(self, key: str) -> None:
        """Prevent deletion of read-only instance variables."""
        if key in self.__dict__ and key in _private_vars:
            raise AttributeError(f"Attempt to unbind read-only instance variable {key}")
        del self.__dict__[key]

    def __repr__(self) -> str:
        """Return string representation of Spharmt instance."""
        if getattr(self, "max_ntrunc", self.nlat - 1) == self.nlat - 1:
            return (
                f"{type(self).__name__}({self.nlon:d}, {self.nlat:d}, "
                f"{self.rsphere:e}, '{self.gridtype}', '{self.legfunc}')"
            )
        return (
            f"{type(self).__name__}({self.nlon:d}, {self.nlat:d}, "
            f"{self.rsphere:e}, '{self.gridtype}', '{self.legfunc}', "
            f"max_ntrunc={self.max_ntrunc:d})"
        )

    def _resolve_grid_layout(
        self, data: np.ndarray, operation_name: str
    ) -> tuple[str, tuple[int, ...]]:
        """Validate grid rank/dimensions and resolve 'c' vs 'legacy' layout."""
        if data.ndim < 2:
            raise ValidationError(
                f"{operation_name} needs at least a rank 2 array, got rank {data.ndim}"
            )

        layout = getattr(self, "layout", "auto")
        if layout == "c":
            if data.shape[-2:] != (self.nlat, self.nlon):
                raise ValidationError(
                    f"{operation_name} needs trailing grid shape ({self.nlat}, {self.nlon}), "
                    f"got {data.shape}"
                )
            return "c", data.shape[:-2]

        if layout == "legacy":
            if data.shape[:2] != (self.nlat, self.nlon):
                raise ValidationError(
                    f"{operation_name} needs an array of size {self.nlat} by {self.nlon}, "
                    f"got {data.shape[0]} by {data.shape[1]}"
                )
            return "legacy", data.shape[2:]

        # layout == "auto"
        if data.ndim == 2:
            if data.shape != (self.nlat, self.nlon):
                raise ValidationError(
                    f"{operation_name} needs an array of size {self.nlat} by {self.nlon}, "
                    f"got {data.shape[0]} by {data.shape[1]}"
                )
            return "c", ()

        is_c = data.shape[-2:] == (self.nlat, self.nlon)
        is_legacy = data.shape[:2] == (self.nlat, self.nlon)
        if is_c and not is_legacy:
            return "c", data.shape[:-2]
        if is_legacy and not is_c:
            return "legacy", data.shape[2:]
        if is_c and is_legacy:
            if data.flags.f_contiguous and not data.flags.c_contiguous:
                return "legacy", data.shape[2:]
            return "c", data.shape[:-2]

        raise ValidationError(
            f"{operation_name} needs an array of size {self.nlat} by {self.nlon}, "
            f"got {data.shape}"
        )

    def _prepare_grid_input(
        self,
        data: FloatArray,
        operation_name: str,
        target_dtype: np.dtype | None = None,
    ) -> tuple[str, int, FloatArray, tuple[int, ...]]:
        """Normalize grid input to C-contiguous (nt, nlat, nlon) without extra copies."""
        arr = data if type(data) is np.ndarray else np.asarray(data)
        resolved_layout, batch_shape = self._resolve_grid_layout(arr, operation_name)
        compute_dtype = (
            self._public_real_dtype(arr)
            if target_dtype is None
            else (
                target_dtype
                if type(target_dtype) is np.dtype
                else np.dtype(target_dtype)
            )
        )
        nt = 1 if not batch_shape else math.prod(batch_shape)

        if resolved_layout == "c":
            reshaped = arr.reshape(nt, self.nlat, self.nlon)
            if reshaped.dtype == compute_dtype and reshaped.flags.c_contiguous:
                c_3d = reshaped
            else:
                c_3d = np.ascontiguousarray(reshaped, dtype=compute_dtype)
        else:
            reshaped = arr.reshape(self.nlat, self.nlon, nt)
            c_3d = np.ascontiguousarray(
                np.moveaxis(reshaped, -1, 0), dtype=compute_dtype
            )

        return resolved_layout, nt, c_3d, batch_shape

    def _prepare_spectral_input(
        self,
        data: ComplexArray,
        operation_name: str,
        target_dtype: np.dtype | None = None,
    ) -> tuple[str, int, int, ComplexArray, tuple[int, ...]]:
        """Normalize spectral input to C-contiguous (nt, nmdim)."""
        return _prepare_spectral_2d(
            data,
            getattr(self, "layout", "auto"),
            getattr(self, "max_ntrunc", self.nlat - 1),
            getattr(self, "precision", "auto"),
            operation_name,
            target_dtype=target_dtype,
        )

    def _prepare_paired_grid_inputs(
        self, ugrid: FloatArray, vgrid: FloatArray, operation_name: str
    ) -> tuple[str, int, FloatArray, FloatArray, tuple[int, ...]]:
        """Validate and normalize a pair of grid arrays with shared compute dtype."""
        u_arr = ugrid if type(ugrid) is np.ndarray else np.asarray(ugrid)
        v_arr = vgrid if type(vgrid) is np.ndarray else np.asarray(vgrid)
        if u_arr.shape != v_arr.shape:
            raise ValidationError("ugrid and vgrid must have the same shape")

        compute_dtype = self._public_real_dtype(u_arr, v_arr)
        layout_u, nt_u, u_3d, batch_u = self._prepare_grid_input(
            u_arr, operation_name, target_dtype=compute_dtype
        )
        layout_v, nt_v, v_3d, batch_v = self._prepare_grid_input(
            v_arr, operation_name, target_dtype=compute_dtype
        )
        if layout_u != layout_v or nt_u != nt_v or batch_u != batch_v:
            raise ValidationError("ugrid and vgrid must have consistent dimensions")
        return layout_u, nt_u, u_3d, v_3d, batch_u

    def _prepare_paired_spectral_inputs(
        self, spec_a: ComplexArray, spec_b: ComplexArray, operation_name: str
    ) -> tuple[str, int, int, ComplexArray, ComplexArray, tuple[int, ...]]:
        """Validate and normalize a pair of spectral arrays with shared compute dtype."""
        return _prepare_paired_spectral_2d(
            spec_a,
            spec_b,
            self._prepare_spectral_input,
            getattr(self, "precision", "auto"),
            operation_name,
        )

    def _restore_grid_output(
        self,
        grid_3d: FloatArray,
        resolved_layout: str,
        batch_shape: tuple[int, ...],
        output_dtype: np.dtype | None = None,
    ) -> FloatArray:
        """Restore (nt, nlat, nlon) Rust output to caller's shape and dtype."""
        array = np.asarray(grid_3d)
        if output_dtype is not None and array.dtype != np.dtype(output_dtype):
            array = array.astype(np.dtype(output_dtype), copy=False)
        if not batch_shape:
            return array[0]
        if resolved_layout == "c":
            return array.reshape(batch_shape + (self.nlat, self.nlon))
        return np.moveaxis(array, 0, -1).reshape((self.nlat, self.nlon) + batch_shape)

    def _restore_spectral_output(
        self,
        spec_2d: ComplexArray,
        resolved_layout: str,
        batch_shape: tuple[int, ...],
        output_dtype: np.dtype | None = None,
    ) -> ComplexArray:
        """Restore (nt, nmdim) Rust output to caller's shape and dtype."""
        return _restore_spectral_nd(
            spec_2d, resolved_layout, batch_shape, output_dtype=output_dtype
        )

    def _validate_ntrunc(self, ntrunc: int | None, max_allowed: int) -> int:
        """Validate and return appropriate ntrunc value."""
        if ntrunc is None:
            return max_allowed
        ntrunc = int(ntrunc)
        if ntrunc < 0 or ntrunc > max_allowed:
            raise ValidationError(
                f"ntrunc must be between 0 and {max_allowed}, got {ntrunc}"
            )
        return ntrunc

    # Legacy internal validation/restoration compatibility helpers
    def _validate_grid_data(
        self, data: FloatArray, operation_name: str
    ) -> tuple[int, FloatArray, tuple[int, ...]]:
        """Validate grid data and return flattened C-order (nt, nlat, nlon) array."""
        _, nt, c_3d, batch_shape = self._prepare_grid_input(data, operation_name)
        return nt, c_3d, batch_shape

    def _validate_spectral_data(
        self, data: ComplexArray, operation_name: str
    ) -> tuple[int, int, ComplexArray, tuple[int, ...]]:
        """Validate spectral data and return flattened C-order (nt, nmdim) array."""
        _, nt, ntrunc, c_2d, batch_shape = self._prepare_spectral_input(
            data, operation_name
        )
        return nt, ntrunc, c_2d, batch_shape

    def _restore_grid_shape(
        self,
        datagrid: FloatArray,
        extra_shape: tuple[int, ...],
        output_dtype: np.dtype | None = None,
    ) -> FloatArray:
        """Restore flattened grid fields according to instance layout."""
        mode = "c" if getattr(self, "layout", "auto") == "c" else "legacy"
        return self._restore_grid_output(datagrid, mode, extra_shape, output_dtype)

    def _restore_spectral_shape(
        self,
        dataspec: ComplexArray,
        extra_shape: tuple[int, ...],
        output_dtype: np.dtype | None = None,
    ) -> ComplexArray:
        """Restore flattened spectral fields according to instance layout."""
        mode = "c" if getattr(self, "layout", "auto") == "c" else "legacy"
        return self._restore_spectral_output(dataspec, mode, extra_shape, output_dtype)

    def _spectogrd_pair(
        self, spec_a: ComplexArray, spec_b: ComplexArray
    ) -> tuple[FloatArray, FloatArray]:
        """Synthesize two scalar spectra together through one batched call."""
        resolved_layout, nt, _, a_2d, b_2d, batch_shape = (
            self._prepare_paired_spectral_inputs(spec_a, spec_b, "_spectogrd_pair")
        )
        if nt == 0:
            real_dtype = np.dtype(
                np.float64 if a_2d.dtype == np.complex128 else np.float32
            )
            empty_3d = np.empty((0, self.nlat, self.nlon), dtype=real_dtype)
            return (
                self._restore_grid_output(empty_3d, resolved_layout, batch_shape),
                self._restore_grid_output(
                    empty_3d.copy(), resolved_layout, batch_shape
                ),
            )

        stacked = np.concatenate((a_2d, b_2d), axis=0)
        grids = _call_backend(
            self._core.spectogrd,
            stacked,
            south_to_north=self.south_to_north,
            operation_name="spectogrd_pair transform",
        )
        return (
            self._restore_grid_output(grids[:nt], resolved_layout, batch_shape),
            self._restore_grid_output(grids[nt:], resolved_layout, batch_shape),
        )

    def _gridfill_expected_spatial(self) -> tuple[int, int] | None:
        return (self.nlat, self.nlon)

    def _gridfill_plan_mask_shape(self) -> tuple[int, ...]:
        return (self.nlat, self.nlon)

    def _getuv_spec_component(
        self, dataspec: ComplexArray, component: str, operation_name: str
    ) -> tuple[FloatArray, FloatArray]:
        """Synthesize wind from a single vorticity or divergence spectral field."""
        if component not in ("div", "vrt"):
            raise ValidationError(
                f'{operation_name} invalid component "{component}"; expected "div" or "vrt"'
            )

        resolved_layout, nt, _, spec_2d, batch_shape = self._prepare_spectral_input(
            dataspec, operation_name
        )
        if nt == 0:
            real_dtype = np.dtype(
                np.float64 if spec_2d.dtype == np.complex128 else np.float32
            )
            empty_3d = np.empty((0, self.nlat, self.nlon), dtype=real_dtype)
            return (
                self._restore_grid_output(empty_3d, resolved_layout, batch_shape),
                self._restore_grid_output(
                    empty_3d.copy(), resolved_layout, batch_shape
                ),
            )

        zeros = np.zeros_like(spec_2d)
        if component == "div":
            u_3d, v_3d = _call_backend(
                self._core.getuv,
                zeros,
                spec_2d,
                south_to_north=self.south_to_north,
                operation_name=f"{operation_name} divergence synthesis",
            )
        else:
            u_3d, v_3d = _call_backend(
                self._core.getuv,
                spec_2d,
                zeros,
                south_to_north=self.south_to_north,
                operation_name=f"{operation_name} vorticity synthesis",
            )
        return (
            self._restore_grid_output(u_3d, resolved_layout, batch_shape),
            self._restore_grid_output(v_3d, resolved_layout, batch_shape),
        )

    def grdtospec(
        self,
        datagrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
        workers: int | None = None,
    ) -> ComplexArray:
        """
        Grid to spectral transform (spherical harmonic analysis).

        Args:
            datagrid: Grid data with shape (..., nlat, nlon) or (nlat, nlon, *extra_dims)
            ntrunc: Optional spectral truncation limit (default: nlat - 1)
            missing_policy: Optional override ('ignore', 'error', 'fill')
            gridfill_kwargs: Optional keyword overrides when missing_policy='fill'
            workers: Optional Rayon worker thread count for this call

        Returns:
            Complex spherical harmonic coefficients preserving native precision and layout
        """
        if workers is not None:
            with _set_workers(workers):
                return self.grdtospec(
                    datagrid,
                    ntrunc,
                    missing_policy=missing_policy,
                    gridfill_kwargs=gridfill_kwargs,
                )
        datagrid = self._preprocess_scalar_missing(
            datagrid, "grdtospec", missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, grid_3d, batch_shape = self._prepare_grid_input(
            datagrid, "grdtospec"
        )
        ntrunc = self._validate_ntrunc(ntrunc, self.max_ntrunc)
        if nt == 0:
            nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
            cdtype = np.dtype(
                np.complex128 if grid_3d.dtype == np.float64 else np.complex64
            )
            return self._restore_spectral_output(
                np.empty((0, nmdim), dtype=cdtype), resolved_layout, batch_shape
            )

        spec_2d = _call_backend(
            self._core.grdtospec,
            grid_3d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="grdtospec transform",
        )
        return self._restore_spectral_output(spec_2d, resolved_layout, batch_shape)

    def spectogrd(
        self, dataspec: ComplexArray, *, workers: int | None = None
    ) -> FloatArray:
        """
        Spectral to grid transform (spherical harmonic synthesis).

        Args:
            dataspec: Complex spectral coefficients
            workers: Optional Rayon worker thread count for this call

        Returns:
            Grid data preserving native precision and layout
        """
        if workers is not None:
            with _set_workers(workers):
                return self.spectogrd(dataspec)
        resolved_layout, nt, _, spec_2d, batch_shape = self._prepare_spectral_input(
            dataspec, "spectogrd"
        )
        if nt == 0:
            rdtype = np.dtype(
                np.float64 if spec_2d.dtype == np.complex128 else np.float32
            )
            return self._restore_grid_output(
                np.empty((0, self.nlat, self.nlon), dtype=rdtype),
                resolved_layout,
                batch_shape,
            )

        grid_3d = _call_backend(
            self._core.spectogrd,
            spec_2d,
            south_to_north=self.south_to_north,
            operation_name="spectogrd transform",
        )
        return self._restore_grid_output(grid_3d, resolved_layout, batch_shape)

    def getvrtdivspec(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
        workers: int | None = None,
    ) -> tuple[ComplexArray, ComplexArray]:
        """Compute spectral coefficients of vorticity and divergence from vector wind."""
        if workers is not None:
            with _set_workers(workers):
                return self.getvrtdivspec(
                    ugrid,
                    vgrid,
                    ntrunc,
                    missing_policy=missing_policy,
                    gridfill_kwargs=gridfill_kwargs,
                )
        ugrid, vgrid = self._preprocess_uv_missing(
            ugrid, vgrid, "getvrtdivspec", missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, u_3d, v_3d, batch_shape = self._prepare_paired_grid_inputs(
            ugrid, vgrid, "getvrtdivspec"
        )
        ntrunc = self._validate_ntrunc(ntrunc, self.max_ntrunc)
        if nt == 0:
            nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
            cdtype = np.dtype(
                np.complex128 if u_3d.dtype == np.float64 else np.complex64
            )
            empty = np.empty((0, nmdim), dtype=cdtype)
            return (
                self._restore_spectral_output(empty, resolved_layout, batch_shape),
                self._restore_spectral_output(
                    empty.copy(), resolved_layout, batch_shape
                ),
            )

        vrt_2d, div_2d = _call_backend(
            self._core.getvrtdivspec,
            u_3d,
            v_3d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="getvrtdivspec transform",
        )
        return (
            self._restore_spectral_output(vrt_2d, resolved_layout, batch_shape),
            self._restore_spectral_output(div_2d, resolved_layout, batch_shape),
        )

    def getvrtspec(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
        workers: int | None = None,
    ) -> ComplexArray:
        """Compute only vorticity spectral coefficients from vector wind."""
        if workers is not None:
            with _set_workers(workers):
                return self.getvrtspec(
                    ugrid,
                    vgrid,
                    ntrunc,
                    missing_policy=missing_policy,
                    gridfill_kwargs=gridfill_kwargs,
                )
        ugrid, vgrid = self._preprocess_uv_missing(
            ugrid, vgrid, "getvrtspec", missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, u_3d, v_3d, batch_shape = self._prepare_paired_grid_inputs(
            ugrid, vgrid, "getvrtspec"
        )
        ntrunc = self._validate_ntrunc(ntrunc, self.max_ntrunc)
        if nt == 0:
            nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
            cdtype = np.dtype(
                np.complex128 if u_3d.dtype == np.float64 else np.complex64
            )
            return self._restore_spectral_output(
                np.empty((0, nmdim), dtype=cdtype), resolved_layout, batch_shape
            )

        vrt_2d = _call_backend(
            self._core.getvrtspec,
            u_3d,
            v_3d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="getvrtspec transform",
        )
        return self._restore_spectral_output(vrt_2d, resolved_layout, batch_shape)

    def getdivspec(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
        workers: int | None = None,
    ) -> ComplexArray:
        """Compute only divergence spectral coefficients from vector wind."""
        if workers is not None:
            with _set_workers(workers):
                return self.getdivspec(
                    ugrid,
                    vgrid,
                    ntrunc,
                    missing_policy=missing_policy,
                    gridfill_kwargs=gridfill_kwargs,
                )
        ugrid, vgrid = self._preprocess_uv_missing(
            ugrid, vgrid, "getdivspec", missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, u_3d, v_3d, batch_shape = self._prepare_paired_grid_inputs(
            ugrid, vgrid, "getdivspec"
        )
        ntrunc = self._validate_ntrunc(ntrunc, self.max_ntrunc)
        if nt == 0:
            nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
            cdtype = np.dtype(
                np.complex128 if u_3d.dtype == np.float64 else np.complex64
            )
            return self._restore_spectral_output(
                np.empty((0, nmdim), dtype=cdtype), resolved_layout, batch_shape
            )

        div_2d = _call_backend(
            self._core.getdivspec,
            u_3d,
            v_3d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="getdivspec transform",
        )
        return self._restore_spectral_output(div_2d, resolved_layout, batch_shape)

    def getuv(
        self,
        vrtspec: ComplexArray,
        divspec: ComplexArray,
        *,
        workers: int | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute vector wind from spectral coefficients of vorticity and divergence."""
        if workers is not None:
            with _set_workers(workers):
                return self.getuv(vrtspec, divspec)
        if np.shape(vrtspec) != np.shape(divspec):
            raise ValidationError("vrtspec and divspec must have the same shape")
        resolved_layout, nt, _, vrt_2d, div_2d, batch_shape = (
            self._prepare_paired_spectral_inputs(vrtspec, divspec, "getuv")
        )
        if nt == 0:
            rdtype = np.dtype(
                np.float64 if vrt_2d.dtype == np.complex128 else np.float32
            )
            empty_3d = np.empty((0, self.nlat, self.nlon), dtype=rdtype)
            return (
                self._restore_grid_output(empty_3d, resolved_layout, batch_shape),
                self._restore_grid_output(
                    empty_3d.copy(), resolved_layout, batch_shape
                ),
            )

        u_3d, v_3d = _call_backend(
            self._core.getuv,
            vrt_2d,
            div_2d,
            south_to_north=self.south_to_north,
            operation_name="getuv transform",
        )
        return (
            self._restore_grid_output(u_3d, resolved_layout, batch_shape),
            self._restore_grid_output(v_3d, resolved_layout, batch_shape),
        )

    def getpsichi_component(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None,
        component: str,
        operation_name: str,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> FloatArray:
        """Compute one streamfunction or velocity-potential grid component."""
        if component not in ("psi", "chi"):
            raise ValidationError(
                f'{operation_name} invalid component "{component}"; expected "psi" or "chi"'
            )
        ugrid, vgrid = self._preprocess_uv_missing(
            ugrid, vgrid, operation_name, missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, u_3d, v_3d, batch_shape = self._prepare_paired_grid_inputs(
            ugrid, vgrid, operation_name
        )
        ntrunc = self._validate_ntrunc(ntrunc, self.max_ntrunc)
        if nt == 0:
            empty = np.empty((0, self.nlat, self.nlon), dtype=u_3d.dtype)
            return self._restore_grid_output(empty, resolved_layout, batch_shape)

        core_fn = self._core.getpsi if component == "psi" else self._core.getchi
        grid_3d = _call_backend(
            core_fn,
            u_3d,
            v_3d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name=f"{operation_name} transform",
        )
        return self._restore_grid_output(grid_3d, resolved_layout, batch_shape)

    def getpsichi_spec_component(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None,
        component: str,
        operation_name: str,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> ComplexArray:
        """Compute one streamfunction or velocity-potential spectrum."""
        if component not in ("psi", "chi"):
            raise ValidationError(
                f'{operation_name} invalid component "{component}"; expected "psi" or "chi"'
            )
        effective_policy: MissingPolicy = (
            cast(MissingPolicy, getattr(self, "missing_policy", "ignore"))
            if missing_policy is None
            else _validate_missing_policy(missing_policy)
        )
        if effective_policy != "ignore":
            ugrid, vgrid = self._preprocess_uv_missing(
                ugrid, vgrid, operation_name, effective_policy, gridfill_kwargs
            )
        vrtspec_monkeypatched = "getvrtspec" in self.__dict__
        divspec_monkeypatched = "getdivspec" in self.__dict__
        if component == "psi":
            source_spec = (
                self.getvrtspec(ugrid, vgrid, ntrunc)
                if vrtspec_monkeypatched or effective_policy == "ignore"
                else self.getvrtspec(ugrid, vgrid, ntrunc, missing_policy="ignore")
            )
        else:
            source_spec = (
                self.getdivspec(ugrid, vgrid, ntrunc)
                if divspec_monkeypatched or effective_policy == "ignore"
                else self.getdivspec(ugrid, vgrid, ntrunc, missing_policy="ignore")
            )
        return self._invlapspec(source_spec, operation_name)

    def getpsispec(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> ComplexArray:
        """Compute streamfunction spectral coefficients without gridding."""
        if missing_policy is None and gridfill_kwargs is None:
            return self.getpsichi_spec_component(
                ugrid, vgrid, ntrunc, component="psi", operation_name="getpsispec"
            )
        return self.getpsichi_spec_component(
            ugrid,
            vgrid,
            ntrunc,
            component="psi",
            operation_name="getpsispec",
            missing_policy=missing_policy,
            gridfill_kwargs=gridfill_kwargs,
        )

    def getchispec(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> ComplexArray:
        """Compute velocity-potential spectral coefficients without gridding."""
        if missing_policy is None and gridfill_kwargs is None:
            return self.getpsichi_spec_component(
                ugrid, vgrid, ntrunc, component="chi", operation_name="getchispec"
            )
        return self.getpsichi_spec_component(
            ugrid,
            vgrid,
            ntrunc,
            component="chi",
            operation_name="getchispec",
            missing_policy=missing_policy,
            gridfill_kwargs=gridfill_kwargs,
        )

    def getpsichispec(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[ComplexArray, ComplexArray]:
        """Compute streamfunction and velocity-potential spectra."""
        ugrid, vgrid = self._preprocess_uv_missing(
            ugrid, vgrid, "getpsichispec", missing_policy, gridfill_kwargs
        )
        if "getvrtdivspec" in self.__dict__:
            vrtspec, divspec = self.getvrtdivspec(ugrid, vgrid, ntrunc)
            if np.shape(vrtspec) != np.shape(divspec):
                raise ValidationError(
                    "vorticity and divergence spectra have inconsistent dimensions"
                )
            return (
                self._invlapspec(vrtspec, "getpsichispec"),
                self._invlapspec(divspec, "getpsichispec"),
            )

        resolved_layout, nt, u_3d, v_3d, batch_shape = self._prepare_paired_grid_inputs(
            ugrid, vgrid, "getpsichispec"
        )
        ntrunc = self._validate_ntrunc(ntrunc, self.max_ntrunc)
        if nt == 0:
            nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
            cdtype = np.dtype(
                np.complex128 if u_3d.dtype == np.float64 else np.complex64
            )
            empty = np.empty((0, nmdim), dtype=cdtype)
            return (
                self._restore_spectral_output(empty, resolved_layout, batch_shape),
                self._restore_spectral_output(
                    empty.copy(), resolved_layout, batch_shape
                ),
            )

        vrt_2d, div_2d = _call_backend(
            self._core.getvrtdivspec,
            u_3d,
            v_3d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="getpsichispec transform",
        )
        psi_2d = _call_backend(
            _spharm_rs.invlap, vrt_2d, self.rsphere, operation_name="invlap"
        )
        chi_2d = _call_backend(
            _spharm_rs.invlap, div_2d, self.rsphere, operation_name="invlap"
        )
        return (
            self._restore_spectral_output(psi_2d, resolved_layout, batch_shape),
            self._restore_spectral_output(chi_2d, resolved_layout, batch_shape),
        )

    def getpsi(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
        workers: int | None = None,
    ) -> FloatArray:
        """Compute streamfunction from vector wind without materializing chi."""
        if workers is not None:
            with _set_workers(workers):
                return self.getpsi(
                    ugrid,
                    vgrid,
                    ntrunc,
                    missing_policy=missing_policy,
                    gridfill_kwargs=gridfill_kwargs,
                )
        if missing_policy is None and gridfill_kwargs is None:
            return self.getpsichi_component(
                ugrid, vgrid, ntrunc, component="psi", operation_name="getpsi"
            )
        return self.getpsichi_component(
            ugrid,
            vgrid,
            ntrunc,
            component="psi",
            operation_name="getpsi",
            missing_policy=missing_policy,
            gridfill_kwargs=gridfill_kwargs,
        )

    def getchi(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
        workers: int | None = None,
    ) -> FloatArray:
        """Compute velocity potential from vector wind without materializing psi."""
        if workers is not None:
            with _set_workers(workers):
                return self.getchi(
                    ugrid,
                    vgrid,
                    ntrunc,
                    missing_policy=missing_policy,
                    gridfill_kwargs=gridfill_kwargs,
                )
        if missing_policy is None and gridfill_kwargs is None:
            return self.getpsichi_component(
                ugrid, vgrid, ntrunc, component="chi", operation_name="getchi"
            )
        return self.getpsichi_component(
            ugrid,
            vgrid,
            ntrunc,
            component="chi",
            operation_name="getchi",
            missing_policy=missing_policy,
            gridfill_kwargs=gridfill_kwargs,
        )

    def getpsichi(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
        workers: int | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute streamfunction and velocity potential from vector wind."""
        if workers is not None:
            with _set_workers(workers):
                return self.getpsichi(
                    ugrid,
                    vgrid,
                    ntrunc,
                    missing_policy=missing_policy,
                    gridfill_kwargs=gridfill_kwargs,
                )
        ugrid, vgrid = self._preprocess_uv_missing(
            ugrid, vgrid, "getpsichi", missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, u_3d, v_3d, batch_shape = self._prepare_paired_grid_inputs(
            ugrid, vgrid, "getpsichi"
        )
        ntrunc = self._validate_ntrunc(ntrunc, self.max_ntrunc)
        if nt == 0:
            empty = np.empty((0, self.nlat, self.nlon), dtype=u_3d.dtype)
            return (
                self._restore_grid_output(empty, resolved_layout, batch_shape),
                self._restore_grid_output(empty.copy(), resolved_layout, batch_shape),
            )

        psi_3d, chi_3d = _call_backend(
            self._core.getpsichi,
            u_3d,
            v_3d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="getpsichi transform",
        )
        return (
            self._restore_grid_output(psi_3d, resolved_layout, batch_shape),
            self._restore_grid_output(chi_3d, resolved_layout, batch_shape),
        )

    def getgrad(
        self, chispec: ComplexArray, *, workers: int | None = None
    ) -> tuple[FloatArray, FloatArray]:
        """Compute vector gradient from spectral coefficients."""
        if workers is not None:
            with _set_workers(workers):
                return self.getgrad(chispec)
        resolved_layout, nt, _, spec_2d, batch_shape = self._prepare_spectral_input(
            chispec, "getgrad"
        )
        if nt == 0:
            rdtype = np.dtype(
                np.float64 if spec_2d.dtype == np.complex128 else np.float32
            )
            empty_3d = np.empty((0, self.nlat, self.nlon), dtype=rdtype)
            return (
                self._restore_grid_output(empty_3d, resolved_layout, batch_shape),
                self._restore_grid_output(
                    empty_3d.copy(), resolved_layout, batch_shape
                ),
            )

        u_3d, v_3d = _call_backend(
            self._core.getgrad,
            spec_2d,
            south_to_north=self.south_to_north,
            operation_name="getgrad transform",
        )
        return (
            self._restore_grid_output(u_3d, resolved_layout, batch_shape),
            self._restore_grid_output(v_3d, resolved_layout, batch_shape),
        )

    def getgrad_pair(
        self,
        spec_a: ComplexArray,
        spec_b: ComplexArray,
        *,
        workers: int | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Compute vector gradients for two scalar spectra in one pass."""
        if workers is not None:
            with _set_workers(workers):
                return self.getgrad_pair(spec_a, spec_b)
        resolved_layout, nt, _, a_2d, b_2d, batch_shape = (
            self._prepare_paired_spectral_inputs(spec_a, spec_b, "getgrad_pair")
        )
        if nt == 0:
            rdtype = np.dtype(np.float64 if a_2d.dtype == np.complex128 else np.float32)
            empty_3d = np.empty((0, self.nlat, self.nlon), dtype=rdtype)
            return (
                self._restore_grid_output(empty_3d, resolved_layout, batch_shape),
                self._restore_grid_output(
                    empty_3d.copy(), resolved_layout, batch_shape
                ),
                self._restore_grid_output(
                    empty_3d.copy(), resolved_layout, batch_shape
                ),
                self._restore_grid_output(
                    empty_3d.copy(), resolved_layout, batch_shape
                ),
            )

        au, av, bu, bv = _call_backend(
            self._core.getgrad_pair,
            a_2d,
            b_2d,
            south_to_north=self.south_to_north,
            operation_name="getgrad_pair transform",
        )
        return (
            self._restore_grid_output(au, resolved_layout, batch_shape),
            self._restore_grid_output(av, resolved_layout, batch_shape),
            self._restore_grid_output(bu, resolved_layout, batch_shape),
            self._restore_grid_output(bv, resolved_layout, batch_shape),
        )

    def specsmooth(
        self,
        datagrid: FloatArray,
        smooth: FloatArray,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> FloatArray:
        """Apply isotropic spectral smoothing to grid data."""
        datagrid = self._preprocess_scalar_missing(
            datagrid, "specsmooth", missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, grid_3d, batch_shape = self._prepare_grid_input(
            datagrid, "specsmooth"
        )
        smooth_arr = np.asarray(smooth)
        if smooth_arr.ndim != 1 or smooth_arr.shape[0] != self.nlat:
            raise ValidationError(
                f"smooth must be rank 1 with size {self.nlat}, got shape {smooth_arr.shape}"
            )
        if nt == 0:
            return self._restore_grid_output(grid_3d, resolved_layout, batch_shape)

        spec_2d = _call_backend(
            self._core.grdtospec,
            grid_3d,
            ntrunc=self.max_ntrunc,
            south_to_north=self.south_to_north,
            operation_name="specsmooth grdtospec",
        )
        smooth_vec = np.ascontiguousarray(smooth_arr, dtype=grid_3d.dtype)
        smoothed_2d = _call_backend(
            _spharm_rs.multsmoothfact,
            spec_2d,
            smooth_vec,
            operation_name="specsmooth multsmoothfact",
        )
        out_3d = _call_backend(
            self._core.spectogrd,
            smoothed_2d,
            south_to_north=self.south_to_north,
            operation_name="specsmooth spectogrd",
        )
        return self._restore_grid_output(out_3d, resolved_layout, batch_shape)


class SpharmTransform(Spharmt):
    """Modern C-order spherical harmonic transform class (defaults to ``layout="c"``)."""

    def __init__(
        self,
        nlon: int,
        nlat: int,
        rsphere: float = DEFAULT_EARTH_RADIUS,
        gridtype: GridType = "regular",
        legfunc: LegendreFunc = "stored",
        precision: PrecisionMode = "auto",
        layout: LayoutMode = "c",
        lat_order: LatOrderMode = "auto",
        lat: FloatArray | None = None,
        missing_policy: MissingPolicy = "error",
        gridfill_kwargs: Mapping[str, Any] | None = None,
        max_ntrunc: int | None = None,
    ) -> None:
        super().__init__(
            nlon=nlon,
            nlat=nlat,
            rsphere=rsphere,
            gridtype=gridtype,
            legfunc=legfunc,
            precision=precision,
            layout=layout,
            lat_order=lat_order,
            lat=lat,
            missing_policy=missing_policy,
            gridfill_kwargs=gridfill_kwargs,
            max_ntrunc=max_ntrunc,
        )


# Standalone functions


def regrid(
    grdin: Spharmt,
    grdout: Spharmt,
    datagrid: FloatArray,
    ntrunc: int | None = None,
    smooth: FloatArray | None = None,
    *,
    missing_policy: MissingPolicy | None = None,
    gridfill_kwargs: Mapping[str, Any] | None = None,
    workers: int | None = None,
) -> FloatArray:
    """Regrid data using spectral interpolation with optional smoothing and truncation."""
    if workers is not None:
        with _set_workers(workers):
            return regrid(
                grdin,
                grdout,
                datagrid,
                ntrunc=ntrunc,
                smooth=smooth,
                missing_policy=missing_policy,
                gridfill_kwargs=gridfill_kwargs,
            )
    datagrid_arr = np.asarray(datagrid)

    if datagrid_arr.ndim < 2:
        raise ValidationError(
            f"regrid needs at least a rank 2 array, got rank {datagrid_arr.ndim}"
        )

    # Validate horizontal shape according to grdin.layout
    grdin._resolve_grid_layout(datagrid_arr, "regrid")

    if smooth is not None:
        smooth_arr = np.asarray(smooth)
        if smooth_arr.ndim != 1 or smooth_arr.shape[0] != grdout.nlat:
            raise ValidationError("smooth must be rank 1 with size grdout.nlat")
    else:
        smooth_arr = None

    if ntrunc is None:
        ntrunc = min(
            getattr(grdout, "max_ntrunc", grdout.nlat - 1),
            getattr(grdin, "max_ntrunc", grdin.nlat - 1),
        )

    datagrid = grdin._preprocess_scalar_missing(
        datagrid, "regrid", missing_policy, gridfill_kwargs
    )
    dataspec = grdin.grdtospec(datagrid, ntrunc, missing_policy="ignore")

    if smooth_arr is not None:
        resolved_layout, nt, _, spec_2d, batch_shape = grdin._prepare_spectral_input(
            dataspec, "regrid"
        )
        if nt > 0:
            smooth_dtype = np.float64 if spec_2d.dtype == np.complex128 else np.float32
            smoothed_2d = _call_backend(
                _spharm_rs.multsmoothfact,
                spec_2d,
                np.ascontiguousarray(smooth_arr, dtype=smooth_dtype),
                operation_name="regrid multsmoothfact",
            )
            dataspec = grdin._restore_spectral_output(
                smoothed_2d, resolved_layout, batch_shape
            )

    return grdout.spectogrd(dataspec)


def _apply_standalone_lap_like(
    dataspec: ComplexArray,
    rsphere: float,
    layout: LayoutMode,
    backend_fn: Callable[..., Any],
    operation_name: str,
) -> ComplexArray:
    """Shared standalone validation and dispatch for `lap` and `invlap`."""
    try:
        rsphere_val = float(rsphere)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"rsphere must be a positive number, got {rsphere!r}"
        ) from exc
    if not math.isfinite(rsphere_val) or rsphere_val <= 0.0:
        raise ValidationError(f"rsphere must be positive, got {rsphere}")

    norm_layout = _validate_layout(layout)
    resolved_layout, nt, _, c_2d, batch_shape = _prepare_spectral_2d(
        dataspec, norm_layout, sys.maxsize, "auto", operation_name
    )

    if nt == 0:
        out_2d = c_2d.copy()
    else:
        out_2d = _call_backend(
            backend_fn,
            c_2d,
            rsphere_val,
            operation_name=operation_name,
        )

    return _restore_spectral_nd(out_2d, resolved_layout, batch_shape)


def lap(
    dataspec: ComplexArray,
    rsphere: float = DEFAULT_EARTH_RADIUS,
    layout: LayoutMode = "auto",
) -> ComplexArray:
    """Apply the spherical Laplacian to triangular spectral coefficients.

    Scales degree-``n`` modes by ``-n * (n + 1) / rsphere**2``.
    Supports 1D ``(nmdim,)``, C-order ``(..., nmdim)``, and legacy ``(nmdim, ...)``
    arrays while preserving ``complex64``/``complex128`` precision and input layout.
    """
    return _apply_standalone_lap_like(dataspec, rsphere, layout, _spharm_rs.lap, "lap")


def invlap(
    dataspec: ComplexArray,
    rsphere: float = DEFAULT_EARTH_RADIUS,
    layout: LayoutMode = "auto",
) -> ComplexArray:
    """Apply the inverse spherical Laplacian to triangular spectral coefficients.

    Scales degree-``n`` modes by ``-rsphere**2 / (n * (n + 1))`` and zeroes ``n = 0``.
    Supports 1D ``(nmdim,)``, C-order ``(..., nmdim)``, and legacy ``(nmdim, ...)``
    arrays while preserving ``complex64``/``complex128`` precision and input layout.
    """
    return _apply_standalone_lap_like(
        dataspec, rsphere, layout, _spharm_rs.invlap, "invlap"
    )


def gaussian_lats_wts(nlat: int) -> tuple[FloatArray, FloatArray]:
    """Compute Gaussian latitudes (degrees north, N2S) and quadrature weights."""
    try:
        lats, wts = _spharm_rs.gaussian_lats_wts(int(nlat))
    except Exception as exc:
        raise SpherepackError(f"Failed to compute Gaussian latitudes: {exc}") from exc
    return np.asarray(lats, dtype=np.float64), np.asarray(wts, dtype=np.float64)


def getspecindx(ntrunc: int) -> tuple[IntArray, IntArray]:
    """Compute indices of zonal wavenumber and degree for spherical harmonic coefficients."""
    if ntrunc < 0:
        raise ValidationError(f"ntrunc must be non-negative, got {ntrunc}")

    nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
    indxm = np.empty(nmdim, dtype=np.intp)
    indxn = np.empty(nmdim, dtype=np.intp)
    pos = 0
    for m in range(ntrunc + 1):
        cnt = ntrunc + 1 - m
        indxm[pos : pos + cnt] = m
        indxn[pos : pos + cnt] = np.arange(m, ntrunc + 1, dtype=np.intp)
        pos += cnt

    return indxm, indxn


def getgeodesicpts(m: int) -> tuple[FloatArray, FloatArray]:
    """Compute lat/lon values (degrees) for icosahedral geodesic points."""
    if m < 2:
        raise ValidationError(f"m must be >= 2, got {m}")

    try:
        lats, lons = _spharm_rs.ihgeod(int(m))
    except Exception as exc:
        raise SpherepackError(f"Failed to compute geodesic points: {exc}") from exc

    return np.asarray(lats, dtype=np.float32), np.asarray(lons, dtype=np.float32)


def legendre(lat: float, ntrunc: int) -> FloatArray:
    """Calculate associated Legendre functions for triangular truncation."""
    if not -90.0 <= lat <= 90.0:
        raise ValidationError(f"lat must be between -90 and 90 degrees, got {lat}")

    if ntrunc < 0:
        raise ValidationError(f"ntrunc must be non-negative, got {ntrunc}")

    try:
        return np.asarray(_spharm_rs.getlegfunc(float(lat), int(ntrunc)))
    except Exception as exc:
        raise SpherepackError(f"Failed to compute Legendre functions: {exc}") from exc


def specintrp(
    lon: float, dataspec: ComplexArray, legfuncs: FloatArray
) -> float | complex:
    """Spectral interpolation to arbitrary point on sphere."""
    spec_arr = np.asarray(dataspec)
    leg_arr = np.asarray(legfuncs)

    ntrunc1 = int(-1.5 + 0.5 * math.sqrt(9.0 - 8.0 * (1.0 - spec_arr.shape[0])))
    ntrunc2 = int(-1.5 + 0.5 * math.sqrt(9.0 - 8.0 * (1.0 - leg_arr.shape[0])))

    if ntrunc1 != ntrunc2:
        raise ValidationError(
            f"dataspec and legfuncs have inconsistent spectral truncations: {ntrunc1} vs {ntrunc2}"
        )

    use_double = (
        spec_arr.dtype == np.complex128
        or leg_arr.dtype == np.float64
        or spec_arr.dtype not in (np.complex64, np.complex128)
    )
    spec_dtype = np.complex128 if use_double else np.complex64
    leg_dtype = np.float64 if use_double else np.float32

    try:
        return _spharm_rs.specintrp(
            float(lon) * DEGREES_TO_RADIANS,
            np.ascontiguousarray(spec_arr, dtype=spec_dtype),
            np.ascontiguousarray(leg_arr, dtype=leg_dtype),
        )
    except Exception as exc:
        raise SpherepackError(f"Spectral interpolation failed: {exc}") from exc


def __getattr__(name: str) -> Any:
    if name == "SpheremackError":
        warnings.warn(
            "SpheremackError is deprecated and will be removed in a future release; "
            "use SpherepackError instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return SpherepackError
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
