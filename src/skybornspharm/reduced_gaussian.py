"""Packed reduced-Gaussian spherical harmonic transforms."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import _spharm_rs
from .spherical_harmonics import (
    DEFAULT_EARTH_RADIUS,
    ComplexArray,
    FloatArray,
    MissingPolicy,
    Spharmt,
    ValidationError,
    _apply_lap_operator_shared,
    _call_backend,
    _gridfill_module,
    _prepare_paired_spectral_2d,
    _prepare_spectral_2d,
    _preprocess_scalar_missing_shared,
    _preprocess_uv_missing_shared,
    _resolve_lat_order,
    _resolve_public_complex_dtype,
    _resolve_public_real_dtype,
    _restore_spectral_nd,
    _validate_gridfill_kwargs,
    _validate_layout,
    _validate_missing_policy,
    _validate_precision,
)

IntArray = NDArray[np.integer]

__all__ = [
    "ReducedGaussianSpharmt",
    "ReducedGaussianTransform",
]

_private_vars = (
    "pl",
    "nlat",
    "npoints",
    "rsphere",
    "gridtype",
    "legfunc",
    "max_ntrunc",
    "precision",
    "layout",
    "lat_order",
    "south_to_north",
    "missing_policy",
)


class ReducedGaussianSpharmt:
    """
    Spherical harmonic transforms for packed reduced Gaussian grids.

    Backed by Pure-Rust `_spharm_rs.RustReducedSpharmCore`, supporting both legacy
    ``(sum(pl), *extra)`` and C-order ``(*lead, sum(pl))`` layouts, native
    ``float32``/``float64`` precision, and zero-copy south-to-north latitude
    ordering.
    """

    def __init__(
        self,
        pl: IntArray,
        rsphere: float = DEFAULT_EARTH_RADIUS,
        legfunc: str = "stored",
        precision: str = "auto",
        layout: str = "auto",
        lat_order: str = "auto",
        lat: FloatArray | None = None,
        missing_policy: MissingPolicy = "error",
        gridfill_kwargs: Mapping[str, Any] | None = None,
        max_ntrunc: int | None = None,
    ) -> None:
        self.pl = self._validate_pl(pl)
        self.nlat = int(self.pl.size)
        self.npoints = int(self.pl.sum())
        self.rsphere = float(rsphere)
        self.gridtype = "reduced_gaussian"
        self.legfunc = self._validate_legfunc(legfunc)
        self.max_ntrunc = Spharmt._validate_max_ntrunc(self.nlat, max_ntrunc)
        self.precision = self._validate_precision(precision)
        self.layout = _validate_layout(layout)
        self.lat_order, self.south_to_north = _resolve_lat_order(
            self.nlat, lat_order, lat
        )
        self.missing_policy = _validate_missing_policy(missing_policy)
        self.gridfill_kwargs = _validate_gridfill_kwargs(gridfill_kwargs)

        if not math.isfinite(self.rsphere) or self.rsphere <= 0.0:
            raise ValidationError(
                f"rsphere must be positive and finite, got {rsphere}"
            )

        self._core = _call_backend(
            _spharm_rs.RustReducedSpharmCore,
            self.pl,
            self.rsphere,
            self.legfunc,
            operation_name="RustReducedSpharmCore initialization",
        )

    @staticmethod
    def _validate_pl(pl: IntArray) -> IntArray:
        arr = np.asarray(pl, dtype=np.int32)
        if arr.ndim != 1:
            raise ValidationError(f"pl must be rank 1, got shape {arr.shape}")
        if arr.size < 3:
            raise ValidationError(f"pl must contain at least 3 rows, got {arr.size}")
        if np.any(arr < 4):
            raise ValidationError("each reduced Gaussian row must contain >= 4 points")
        return np.ascontiguousarray(arr)

    @staticmethod
    def _validate_legfunc(legfunc: str) -> str:
        if legfunc not in ("stored", "computed"):
            raise ValidationError(
                f'legfunc must be "stored" or "computed", got "{legfunc}"'
            )
        return legfunc

    @staticmethod
    def _validate_precision(precision: str) -> str:
        return _validate_precision(precision)

    def _public_real_dtype(self, *arrays: np.ndarray) -> np.dtype:
        return _resolve_public_real_dtype(self.precision, *arrays)

    def _public_complex_dtype(self, *arrays: np.ndarray) -> np.dtype:
        return _resolve_public_complex_dtype(self.precision, *arrays)

    def __setattr__(self, key: str, val) -> None:
        if key in self.__dict__ and key in _private_vars:
            raise AttributeError(f"Attempt to rebind read-only instance variable {key}")
        self.__dict__[key] = val

    def __delattr__(self, key: str) -> None:
        if key in self.__dict__ and key in _private_vars:
            raise AttributeError(f"Attempt to unbind read-only instance variable {key}")
        del self.__dict__[key]

    def __repr__(self) -> str:
        if getattr(self, "max_ntrunc", self.nlat - 1) == self.nlat - 1:
            return (
                f"{type(self).__name__}(nlat={self.nlat:d}, "
                f"npoints={self.npoints:d}, rsphere={self.rsphere:e}, "
                f"precision='{self.precision}')"
            )
        return (
            f"{type(self).__name__}(nlat={self.nlat:d}, "
            f"npoints={self.npoints:d}, rsphere={self.rsphere:e}, "
            f"precision='{self.precision}', max_ntrunc={self.max_ntrunc:d})"
        )

    def close(self) -> None:
        """Compatibility no-op for callers that manage transform lifetimes."""

    def _validate_ntrunc(self, ntrunc: int | None) -> int:
        max_allowed = getattr(self, "max_ntrunc", self.nlat - 1)
        if ntrunc is None:
            return max_allowed
        ntrunc = int(ntrunc)
        if ntrunc < 0 or ntrunc > max_allowed:
            raise ValidationError(
                f"ntrunc must be between 0 and {max_allowed}, got {ntrunc}"
            )
        return ntrunc

    def _resolve_grid_layout(
        self, data: np.ndarray, operation_name: str
    ) -> tuple[str, tuple[int, ...]]:
        if data.ndim < 1:
            raise ValidationError(
                f"{operation_name} needs at least a rank 1 packed array, "
                f"got rank {data.ndim}"
            )

        if data.ndim == 1:
            if data.shape[0] != self.npoints:
                raise ValidationError(
                    f"{operation_name} needs a packed first dimension of "
                    f"{self.npoints}, got {data.shape[0]}"
                )
            return "c", ()

        if self.layout == "c":
            if data.shape[-1] != self.npoints:
                raise ValidationError(
                    f"{operation_name} needs a packed trailing dimension of "
                    f"{self.npoints}, got {data.shape[-1]}"
                )
            return "c", data.shape[:-1]

        if self.layout == "legacy":
            if data.shape[0] != self.npoints:
                raise ValidationError(
                    f"{operation_name} needs a packed first dimension of "
                    f"{self.npoints}, got {data.shape[0]}"
                )
            return "legacy", data.shape[1:]

        is_c = data.shape[-1] == self.npoints
        is_legacy = data.shape[0] == self.npoints
        if is_c and not is_legacy:
            return "c", data.shape[:-1]
        if is_legacy and not is_c:
            return "legacy", data.shape[1:]
        if is_c and is_legacy:
            if data.flags.f_contiguous and not data.flags.c_contiguous:
                return "legacy", data.shape[1:]
            return "c", data.shape[:-1]

        raise ValidationError(
            f"{operation_name} needs a packed dimension of {self.npoints}, "
            f"got shape {data.shape}"
        )

    def _prepare_grid_input(
        self,
        data: FloatArray,
        operation_name: str,
        target_dtype: np.dtype | None = None,
    ) -> tuple[str, int, FloatArray, tuple[int, ...]]:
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

        if arr.ndim == 1:
            reshaped = arr.reshape(1, self.npoints)
            c_2d = (
                reshaped
                if reshaped.dtype == compute_dtype and reshaped.flags.c_contiguous
                else np.ascontiguousarray(reshaped, dtype=compute_dtype)
            )
        elif resolved_layout == "c":
            reshaped = arr.reshape(nt, self.npoints)
            c_2d = (
                reshaped
                if reshaped.dtype == compute_dtype and reshaped.flags.c_contiguous
                else np.ascontiguousarray(reshaped, dtype=compute_dtype)
            )
        else:
            c_2d = np.ascontiguousarray(
                np.moveaxis(arr.reshape(self.npoints, nt), 0, -1),
                dtype=compute_dtype,
            )

        return resolved_layout, nt, c_2d, batch_shape

    def _prepare_spectral_input(
        self,
        data: ComplexArray,
        operation_name: str,
        target_dtype: np.dtype | None = None,
    ) -> tuple[str, int, int, ComplexArray, tuple[int, ...]]:
        arr = data if type(data) is np.ndarray else np.asarray(data)
        if arr.ndim < 1:
            raise ValidationError(
                f"{operation_name} needs at least a rank 1 spectrum, got rank {arr.ndim}"
            )
        return _prepare_spectral_2d(
            arr,
            self.layout,
            getattr(self, "max_ntrunc", self.nlat - 1),
            self.precision,
            operation_name,
            target_dtype=target_dtype,
        )

    def _prepare_paired_grid_inputs(
        self, ugrid: FloatArray, vgrid: FloatArray, operation_name: str
    ) -> tuple[str, int, FloatArray, FloatArray, tuple[int, ...]]:
        u_arr = ugrid if type(ugrid) is np.ndarray else np.asarray(ugrid)
        v_arr = vgrid if type(vgrid) is np.ndarray else np.asarray(vgrid)
        if u_arr.shape != v_arr.shape:
            raise ValidationError("ugrid and vgrid must have the same shape")

        compute_dtype = self._public_real_dtype(u_arr, v_arr)
        layout_u, nt_u, u_2d, batch_u = self._prepare_grid_input(
            u_arr, operation_name, target_dtype=compute_dtype
        )
        layout_v, nt_v, v_2d, batch_v = self._prepare_grid_input(
            v_arr, operation_name, target_dtype=compute_dtype
        )
        if layout_u != layout_v or nt_u != nt_v or batch_u != batch_v:
            raise ValidationError("ugrid and vgrid must have consistent dimensions")
        return layout_u, nt_u, u_2d, v_2d, batch_u

    def _prepare_paired_spectral_inputs(
        self, spec_a: ComplexArray, spec_b: ComplexArray, operation_name: str
    ) -> tuple[str, int, int, ComplexArray, ComplexArray, tuple[int, ...]]:
        return _prepare_paired_spectral_2d(
            spec_a,
            spec_b,
            self._prepare_spectral_input,
            self.precision,
            operation_name,
        )

    def _restore_grid_output(
        self,
        grid_2d: FloatArray,
        resolved_layout: str,
        batch_shape: tuple[int, ...],
        output_dtype: np.dtype | None = None,
    ) -> FloatArray:
        array = np.asarray(grid_2d)
        if output_dtype is not None and array.dtype != np.dtype(output_dtype):
            array = array.astype(np.dtype(output_dtype), copy=False)
        if not batch_shape:
            return array[0]
        if resolved_layout == "c":
            return array.reshape(batch_shape + (self.npoints,))
        return np.moveaxis(array, 0, -1).reshape((self.npoints,) + batch_shape)

    def _restore_spectral_output(
        self,
        spec_2d: ComplexArray,
        resolved_layout: str,
        batch_shape: tuple[int, ...],
        output_dtype: np.dtype | None = None,
    ) -> ComplexArray:
        return _restore_spectral_nd(
            spec_2d, resolved_layout, batch_shape, output_dtype=output_dtype
        )

    # Legacy internal adapters used by Skyborn's ReducedVectorWind (expects (npoints, nt) <-> (nmdim, nt))
    def _validate_grid_data(
        self, data: FloatArray, operation_name: str
    ) -> tuple[int, FloatArray, tuple[int, ...]]:
        _, nt, c_2d, batch_shape = self._prepare_grid_input(data, operation_name)
        return nt, c_2d, batch_shape

    def _validate_spectral_data(
        self, data: ComplexArray, operation_name: str
    ) -> tuple[int, int, ComplexArray, tuple[int, ...]]:
        _, nt, ntrunc, c_2d, batch_shape = self._prepare_spectral_input(
            data, operation_name
        )
        return nt, ntrunc, c_2d, batch_shape

    def _validate_paired_grid_data(
        self, ugrid: FloatArray, vgrid: FloatArray, operation_name: str
    ) -> tuple[int, FloatArray, FloatArray, tuple[int, ...]]:
        if np.shape(ugrid) != np.shape(vgrid):
            raise ValidationError("ugrid and vgrid must have the same shape")
        nt, u_norm, extra_shape = self._validate_grid_data(ugrid, operation_name)
        _, v_norm, v_extra_shape = self._validate_grid_data(vgrid, operation_name)
        if extra_shape != v_extra_shape:
            raise ValidationError("ugrid and vgrid must have consistent dimensions")
        return nt, u_norm, v_norm, extra_shape

    def _validate_paired_spectral_data(
        self, spec_a: ComplexArray, spec_b: ComplexArray, operation_name: str
    ) -> tuple[int, int, ComplexArray, ComplexArray, tuple[int, ...]]:
        if np.shape(spec_a) != np.shape(spec_b):
            raise ValidationError("paired spectra must have the same shape")
        nt_a, ntrunc_a, a_norm, extra_shape = self._validate_spectral_data(
            spec_a, operation_name
        )
        nt_b, ntrunc_b, b_norm, b_extra_shape = self._validate_spectral_data(
            spec_b, operation_name
        )
        if nt_a != nt_b or ntrunc_a != ntrunc_b or extra_shape != b_extra_shape:
            raise ValidationError("paired spectra must have consistent dimensions")
        return nt_a, ntrunc_a, a_norm, b_norm, extra_shape

    def _restore_spectral_shape(
        self,
        dataspec: ComplexArray,
        extra_shape: tuple[int, ...],
        output_dtype: np.dtype | None = None,
    ) -> ComplexArray:
        arr = np.asarray(dataspec)
        if not extra_shape:
            result = arr[:, 0]
        else:
            result = arr.reshape((arr.shape[0],) + extra_shape)
        if output_dtype is None:
            if self.precision == "double":
                output_dtype = np.dtype(np.complex128)
            elif self.precision == "single":
                output_dtype = np.dtype(np.complex64)
        if output_dtype is not None:
            result = result.astype(np.dtype(output_dtype), copy=False)
        return result

    def _restore_grid_shape(
        self,
        datagrid: FloatArray,
        extra_shape: tuple[int, ...],
        output_dtype: np.dtype | None = None,
    ) -> FloatArray:
        arr = np.asarray(datagrid)
        if not extra_shape:
            result = arr[:, 0]
        else:
            result = arr.reshape((self.npoints,) + extra_shape)
        if output_dtype is None:
            if self.precision == "double":
                output_dtype = np.dtype(np.float64)
            elif self.precision == "single":
                output_dtype = np.dtype(np.float32)
        if output_dtype is not None:
            result = result.astype(np.dtype(output_dtype), copy=False)
        return result

    def _analyze_scalar(
        self,
        datagrid: FloatArray,
        ntrunc: int | None = None,
        c_order: bool = False,
    ) -> ComplexArray:
        ntrunc = self._validate_ntrunc(ntrunc)
        arr = np.asarray(datagrid)
        c_2d = np.ascontiguousarray(arr if c_order else arr.T)
        spec_2d = _call_backend(
            self._core.grdtospec,
            c_2d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian grdtospec",
        )
        return spec_2d if c_order else spec_2d.T

    def _synthesize_scalar(
        self,
        dataspec: ComplexArray,
        ntrunc: int | None = None,
        c_order: bool = False,
    ) -> FloatArray:
        self._validate_ntrunc(ntrunc)
        arr = np.asarray(dataspec)
        c_2d = np.ascontiguousarray(arr if c_order else arr.T)
        grid_2d = _call_backend(
            self._core.spectogrd,
            c_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian spectogrd",
        )
        return grid_2d if c_order else grid_2d.T

    def _synthesize_scalar_pair(
        self,
        dataspec_a: ComplexArray,
        dataspec_b: ComplexArray,
        ntrunc: int | None = None,
        c_order: bool = False,
    ) -> tuple[FloatArray, FloatArray]:
        self._validate_ntrunc(ntrunc)
        arr_a = np.asarray(dataspec_a)
        arr_b = np.asarray(dataspec_b)
        a_2d = np.ascontiguousarray(arr_a if c_order else arr_a.T)
        b_2d = np.ascontiguousarray(arr_b if c_order else arr_b.T)
        grid_a, grid_b = _call_backend(
            self._core.spectogrd_pair,
            a_2d,
            b_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian paired spectogrd",
        )
        return (grid_a, grid_b) if c_order else (grid_a.T, grid_b.T)

    def _analyze_wind(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        c_order: bool = False,
    ) -> tuple[ComplexArray, ComplexArray]:
        ntrunc = self._validate_ntrunc(ntrunc)
        u_arr = np.asarray(ugrid)
        v_arr = np.asarray(vgrid)
        u_2d = np.ascontiguousarray(u_arr if c_order else u_arr.T)
        v_2d = np.ascontiguousarray(v_arr if c_order else v_arr.T)
        vrt, div = _call_backend(
            self._core.getvrtdivspec,
            u_2d,
            v_2d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian vector analysis",
        )
        return (vrt, div) if c_order else (vrt.T, div.T)

    def _analyze_vorticity(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        c_order: bool = False,
    ) -> ComplexArray:
        ntrunc = self._validate_ntrunc(ntrunc)
        u_arr = np.asarray(ugrid)
        v_arr = np.asarray(vgrid)
        u_2d = np.ascontiguousarray(u_arr if c_order else u_arr.T)
        v_2d = np.ascontiguousarray(v_arr if c_order else v_arr.T)
        vrt = _call_backend(
            self._core.getvrtspec,
            u_2d,
            v_2d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian vorticity analysis",
        )
        return vrt if c_order else vrt.T

    def _analyze_divergence(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        c_order: bool = False,
    ) -> ComplexArray:
        ntrunc = self._validate_ntrunc(ntrunc)
        u_arr = np.asarray(ugrid)
        v_arr = np.asarray(vgrid)
        u_2d = np.ascontiguousarray(u_arr if c_order else u_arr.T)
        v_2d = np.ascontiguousarray(v_arr if c_order else v_arr.T)
        div = _call_backend(
            self._core.getdivspec,
            u_2d,
            v_2d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian divergence analysis",
        )
        return div if c_order else div.T

    def _synthesize_gradient(
        self,
        dataspec: ComplexArray,
        ntrunc: int | None = None,
        c_order: bool = False,
    ) -> tuple[FloatArray, FloatArray]:
        self._validate_ntrunc(ntrunc)
        arr = np.asarray(dataspec)
        c_2d = np.ascontiguousarray(arr if c_order else arr.T)
        ugrad, vgrad = _call_backend(
            self._core.getgrad,
            c_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian gradient synthesis",
        )
        return (ugrad, vgrad) if c_order else (ugrad.T, vgrad.T)

    def _synthesize_gradient_pair(
        self,
        dataspec_a: ComplexArray,
        dataspec_b: ComplexArray,
        ntrunc: int | None = None,
        c_order: bool = False,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        self._validate_ntrunc(ntrunc)
        arr_a = np.asarray(dataspec_a)
        arr_b = np.asarray(dataspec_b)
        a_2d = np.ascontiguousarray(arr_a if c_order else arr_a.T)
        b_2d = np.ascontiguousarray(arr_b if c_order else arr_b.T)
        au, av, bu, bv = _call_backend(
            self._core.getgrad_pair,
            a_2d,
            b_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian paired gradient synthesis",
        )
        return (au, av, bu, bv) if c_order else (au.T, av.T, bu.T, bv.T)

    def _invlap(self, dataspec: ComplexArray, c_order: bool = False) -> ComplexArray:
        arr = np.asarray(dataspec)
        c_2d = np.ascontiguousarray(arr if c_order else arr.T)
        inv = _call_backend(
            _spharm_rs.invlap,
            c_2d,
            self.rsphere,
            operation_name="reduced Gaussian invlap",
        )
        return inv if c_order else inv.T

    def _apply_lap_operator(
        self,
        dataspec: ComplexArray,
        backend_fn: Any,
        backend_op_name: str,
        operation_name: str,
    ) -> ComplexArray:
        return _apply_lap_operator_shared(
            self, dataspec, backend_fn, backend_op_name, operation_name
        )

    def _invlapspec(
        self, dataspec: ComplexArray, operation_name: str = "_invlapspec"
    ) -> ComplexArray:
        return _apply_lap_operator_shared(
            self, dataspec, _spharm_rs.invlap, "invlap", operation_name
        )

    def _lapspec(
        self, dataspec: ComplexArray, operation_name: str = "_lapspec"
    ) -> ComplexArray:
        return _apply_lap_operator_shared(
            self, dataspec, _spharm_rs.lap, "lap", operation_name
        )

    def _preprocess_scalar_missing(
        self,
        datagrid: FloatArray,
        operation_name: str,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> FloatArray:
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
        """Fill missing values in a packed reduced Gaussian scalar field."""
        gf = _gridfill_module()
        lat_ord = "south_to_north" if self.south_to_north else "north_to_south"
        return gf._gridfill_impl(
            data,
            mask=mask,
            gridtype="reduced_gaussian",
            pl=self.pl,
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
        """Fill missing values in packed reduced Gaussian vector winds ``(u, v)``."""
        gf = _gridfill_module()
        lat_ord = "south_to_north" if self.south_to_north else "north_to_south"
        return gf._gridfill_vector_impl(
            u,
            v,
            mask=mask,
            mask_u=mask_u,
            mask_v=mask_v,
            gridtype="reduced_gaussian",
            pl=self.pl,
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
        """Build a reusable `GridFillPlan` bound to this reduced Gaussian transform."""
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != (self.npoints,):
            raise ValidationError(
                f"gridfill_plan mask must have shape ({self.npoints},), got {mask_arr.shape}"
            )
        gf = _gridfill_module()
        lat_ord = "south_to_north" if self.south_to_north else "north_to_south"
        return gf.GridFillPlan(
            mask_arr,
            gridtype="reduced_gaussian",
            pl=self.pl,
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

    # Public API
    def grdtospec(
        self,
        datagrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> ComplexArray:
        """Analyze packed reduced Gaussian scalar data into `spharm` spectra."""
        datagrid = self._preprocess_scalar_missing(
            datagrid, "grdtospec", missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, grid_2d, batch_shape = self._prepare_grid_input(
            datagrid, "grdtospec"
        )
        ntrunc = self._validate_ntrunc(ntrunc)
        if nt == 0:
            nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
            cdtype = np.dtype(
                np.complex128 if grid_2d.dtype == np.float64 else np.complex64
            )
            return self._restore_spectral_output(
                np.empty((0, nmdim), dtype=cdtype), resolved_layout, batch_shape
            )

        spec_2d = _call_backend(
            self._core.grdtospec,
            grid_2d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian grdtospec",
        )
        return self._restore_spectral_output(spec_2d, resolved_layout, batch_shape)

    def spectogrd(self, dataspec: ComplexArray) -> FloatArray:
        """Synthesize `spharm` spectra onto the packed reduced Gaussian grid."""
        resolved_layout, nt, _, spec_2d, batch_shape = self._prepare_spectral_input(
            dataspec, "spectogrd"
        )
        if nt == 0:
            rdtype = np.dtype(
                np.float64 if spec_2d.dtype == np.complex128 else np.float32
            )
            return self._restore_grid_output(
                np.empty((0, self.npoints), dtype=rdtype),
                resolved_layout,
                batch_shape,
            )

        grid_2d = _call_backend(
            self._core.spectogrd,
            spec_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian spectogrd",
        )
        return self._restore_grid_output(grid_2d, resolved_layout, batch_shape)

    def _spectogrd_pair(
        self, spec_a: ComplexArray, spec_b: ComplexArray
    ) -> tuple[FloatArray, FloatArray]:
        """Synthesize two scalar spectra together through one batched call."""
        resolved_layout, nt, _, a_2d, b_2d, batch_shape = (
            self._prepare_paired_spectral_inputs(spec_a, spec_b, "_spectogrd_pair")
        )
        if nt == 0:
            rdtype = np.dtype(np.float64 if a_2d.dtype == np.complex128 else np.float32)
            empty = np.empty((0, self.npoints), dtype=rdtype)
            return (
                self._restore_grid_output(empty, resolved_layout, batch_shape),
                self._restore_grid_output(empty.copy(), resolved_layout, batch_shape),
            )

        grid_a, grid_b = _call_backend(
            self._core.spectogrd_pair,
            a_2d,
            b_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian paired spectogrd",
        )
        return (
            self._restore_grid_output(grid_a, resolved_layout, batch_shape),
            self._restore_grid_output(grid_b, resolved_layout, batch_shape),
        )

    def getvrtdivspec(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[ComplexArray, ComplexArray]:
        """Compute vorticity and divergence spectra from packed reduced-grid winds."""
        ugrid, vgrid = self._preprocess_uv_missing(
            ugrid, vgrid, "getvrtdivspec", missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, u_2d, v_2d, batch_shape = self._prepare_paired_grid_inputs(
            ugrid, vgrid, "getvrtdivspec"
        )
        ntrunc = self._validate_ntrunc(ntrunc)
        if nt == 0:
            nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
            cdtype = np.dtype(
                np.complex128 if u_2d.dtype == np.float64 else np.complex64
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
            u_2d,
            v_2d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian vector analysis",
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
    ) -> ComplexArray:
        """Compute only vorticity spectral coefficients from packed winds."""
        ugrid, vgrid = self._preprocess_uv_missing(
            ugrid, vgrid, "getvrtspec", missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, u_2d, v_2d, batch_shape = self._prepare_paired_grid_inputs(
            ugrid, vgrid, "getvrtspec"
        )
        ntrunc = self._validate_ntrunc(ntrunc)
        if nt == 0:
            nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
            cdtype = np.dtype(
                np.complex128 if u_2d.dtype == np.float64 else np.complex64
            )
            return self._restore_spectral_output(
                np.empty((0, nmdim), dtype=cdtype), resolved_layout, batch_shape
            )

        vrt_2d = _call_backend(
            self._core.getvrtspec,
            u_2d,
            v_2d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian vorticity analysis",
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
    ) -> ComplexArray:
        """Compute only divergence spectral coefficients from packed winds."""
        ugrid, vgrid = self._preprocess_uv_missing(
            ugrid, vgrid, "getdivspec", missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, u_2d, v_2d, batch_shape = self._prepare_paired_grid_inputs(
            ugrid, vgrid, "getdivspec"
        )
        ntrunc = self._validate_ntrunc(ntrunc)
        if nt == 0:
            nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
            cdtype = np.dtype(
                np.complex128 if u_2d.dtype == np.float64 else np.complex64
            )
            return self._restore_spectral_output(
                np.empty((0, nmdim), dtype=cdtype), resolved_layout, batch_shape
            )

        div_2d = _call_backend(
            self._core.getdivspec,
            u_2d,
            v_2d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian divergence analysis",
        )
        return self._restore_spectral_output(div_2d, resolved_layout, batch_shape)

    def getuv(
        self, vrtspec: ComplexArray, divspec: ComplexArray
    ) -> tuple[FloatArray, FloatArray]:
        """Synthesize packed reduced-grid winds from vorticity/divergence spectra."""
        resolved_layout, nt, _, vrt_2d, div_2d, batch_shape = (
            self._prepare_paired_spectral_inputs(vrtspec, divspec, "getuv")
        )
        if nt == 0:
            rdtype = np.dtype(
                np.float64 if vrt_2d.dtype == np.complex128 else np.float32
            )
            empty = np.empty((0, self.npoints), dtype=rdtype)
            return (
                self._restore_grid_output(empty, resolved_layout, batch_shape),
                self._restore_grid_output(empty.copy(), resolved_layout, batch_shape),
            )

        u_2d, v_2d = _call_backend(
            self._core.getuv,
            vrt_2d,
            div_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian getuv",
        )
        return (
            self._restore_grid_output(u_2d, resolved_layout, batch_shape),
            self._restore_grid_output(v_2d, resolved_layout, batch_shape),
        )

    def getgrad(self, chispec: ComplexArray) -> tuple[FloatArray, FloatArray]:
        """Compute the packed reduced-grid vector gradient of a scalar spectrum."""
        resolved_layout, nt, _, spec_2d, batch_shape = self._prepare_spectral_input(
            chispec, "getgrad"
        )
        if nt == 0:
            rdtype = np.dtype(
                np.float64 if spec_2d.dtype == np.complex128 else np.float32
            )
            empty = np.empty((0, self.npoints), dtype=rdtype)
            return (
                self._restore_grid_output(empty, resolved_layout, batch_shape),
                self._restore_grid_output(empty.copy(), resolved_layout, batch_shape),
            )

        ugrad_2d, vgrad_2d = _call_backend(
            self._core.getgrad,
            spec_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian gradient synthesis",
        )
        return (
            self._restore_grid_output(ugrad_2d, resolved_layout, batch_shape),
            self._restore_grid_output(vgrad_2d, resolved_layout, batch_shape),
        )

    def getgrad_pair(
        self, spec_a: ComplexArray, spec_b: ComplexArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Compute packed reduced-grid gradients for two scalar spectra at once."""
        resolved_layout, nt, _, a_2d, b_2d, batch_shape = (
            self._prepare_paired_spectral_inputs(spec_a, spec_b, "getgrad_pair")
        )
        if nt == 0:
            rdtype = np.dtype(np.float64 if a_2d.dtype == np.complex128 else np.float32)
            empty = np.empty((0, self.npoints), dtype=rdtype)
            return (
                self._restore_grid_output(empty, resolved_layout, batch_shape),
                self._restore_grid_output(empty.copy(), resolved_layout, batch_shape),
                self._restore_grid_output(empty.copy(), resolved_layout, batch_shape),
                self._restore_grid_output(empty.copy(), resolved_layout, batch_shape),
            )

        au, av, bu, bv = _call_backend(
            self._core.getgrad_pair,
            a_2d,
            b_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian paired gradient synthesis",
        )
        return (
            self._restore_grid_output(au, resolved_layout, batch_shape),
            self._restore_grid_output(av, resolved_layout, batch_shape),
            self._restore_grid_output(bu, resolved_layout, batch_shape),
            self._restore_grid_output(bv, resolved_layout, batch_shape),
        )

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

    def _psichi_spec_2d(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None,
        component: str | None,
        operation_name: str,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ):
        """Analyze winds and apply inverse Laplacian directly in 2D (nt, nmdim)."""
        ugrid, vgrid = self._preprocess_uv_missing(
            ugrid, vgrid, operation_name, missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, u_2d, v_2d, batch_shape = self._prepare_paired_grid_inputs(
            ugrid, vgrid, operation_name
        )
        ntrunc = self._validate_ntrunc(ntrunc)
        if nt == 0:
            nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
            cdtype = np.dtype(
                np.complex128 if u_2d.dtype == np.float64 else np.complex64
            )
            empty = np.empty((0, nmdim), dtype=cdtype)
            if component is None:
                return resolved_layout, nt, (empty, empty.copy()), batch_shape
            return resolved_layout, nt, empty, batch_shape

        if component is None:
            vrt_2d, div_2d = _call_backend(
                self._core.getvrtdivspec,
                u_2d,
                v_2d,
                ntrunc=ntrunc,
                south_to_north=self.south_to_north,
                operation_name=f"{operation_name} vector analysis",
            )
            psi_2d = _call_backend(
                _spharm_rs.invlap,
                vrt_2d,
                self.rsphere,
                operation_name="reduced Gaussian invlap",
            )
            chi_2d = _call_backend(
                _spharm_rs.invlap,
                div_2d,
                self.rsphere,
                operation_name="reduced Gaussian invlap",
            )
            return resolved_layout, nt, (psi_2d, chi_2d), batch_shape

        core_fn = self._core.getvrtspec if component == "psi" else self._core.getdivspec
        spec_2d = _call_backend(
            core_fn,
            u_2d,
            v_2d,
            ntrunc=ntrunc,
            south_to_north=self.south_to_north,
            operation_name=f"{operation_name} analysis",
        )
        inv_2d = _call_backend(
            _spharm_rs.invlap,
            spec_2d,
            self.rsphere,
            operation_name="reduced Gaussian invlap",
        )
        return resolved_layout, nt, inv_2d, batch_shape

    def getpsispec(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> ComplexArray:
        """Compute streamfunction spectral coefficients from packed winds."""
        resolved_layout, _, psi_2d, batch_shape = self._psichi_spec_2d(
            ugrid,
            vgrid,
            ntrunc,
            "psi",
            "getpsispec",
            missing_policy,
            gridfill_kwargs,
        )
        return self._restore_spectral_output(psi_2d, resolved_layout, batch_shape)

    def getchispec(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> ComplexArray:
        """Compute velocity-potential spectral coefficients from packed winds."""
        resolved_layout, _, chi_2d, batch_shape = self._psichi_spec_2d(
            ugrid,
            vgrid,
            ntrunc,
            "chi",
            "getchispec",
            missing_policy,
            gridfill_kwargs,
        )
        return self._restore_spectral_output(chi_2d, resolved_layout, batch_shape)

    def getpsichispec(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[ComplexArray, ComplexArray]:
        """Compute streamfunction and velocity-potential spectra from packed winds."""
        resolved_layout, _, (psi_2d, chi_2d), batch_shape = self._psichi_spec_2d(
            ugrid,
            vgrid,
            ntrunc,
            None,
            "getpsichispec",
            missing_policy,
            gridfill_kwargs,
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
    ) -> FloatArray:
        """Compute streamfunction from packed winds without materializing chi."""
        resolved_layout, nt, psi_2d, batch_shape = self._psichi_spec_2d(
            ugrid,
            vgrid,
            ntrunc,
            "psi",
            "getpsi",
            missing_policy,
            gridfill_kwargs,
        )
        if nt == 0:
            rdtype = np.dtype(
                np.float64 if psi_2d.dtype == np.complex128 else np.float32
            )
            return self._restore_grid_output(
                np.empty((0, self.npoints), dtype=rdtype),
                resolved_layout,
                batch_shape,
            )
        grid_2d = _call_backend(
            self._core.spectogrd,
            psi_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian spectogrd",
        )
        return self._restore_grid_output(grid_2d, resolved_layout, batch_shape)

    def getchi(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> FloatArray:
        """Compute velocity potential from packed winds without materializing psi."""
        resolved_layout, nt, chi_2d, batch_shape = self._psichi_spec_2d(
            ugrid,
            vgrid,
            ntrunc,
            "chi",
            "getchi",
            missing_policy,
            gridfill_kwargs,
        )
        if nt == 0:
            rdtype = np.dtype(
                np.float64 if chi_2d.dtype == np.complex128 else np.float32
            )
            return self._restore_grid_output(
                np.empty((0, self.npoints), dtype=rdtype),
                resolved_layout,
                batch_shape,
            )
        grid_2d = _call_backend(
            self._core.spectogrd,
            chi_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian spectogrd",
        )
        return self._restore_grid_output(grid_2d, resolved_layout, batch_shape)

    def getpsichi(
        self,
        ugrid: FloatArray,
        vgrid: FloatArray,
        ntrunc: int | None = None,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute streamfunction and velocity potential from packed winds."""
        resolved_layout, nt, (psi_2d, chi_2d), batch_shape = self._psichi_spec_2d(
            ugrid,
            vgrid,
            ntrunc,
            None,
            "getpsichi",
            missing_policy,
            gridfill_kwargs,
        )
        if nt == 0:
            rdtype = np.dtype(
                np.float64 if psi_2d.dtype == np.complex128 else np.float32
            )
            empty = np.empty((0, self.npoints), dtype=rdtype)
            return (
                self._restore_grid_output(empty, resolved_layout, batch_shape),
                self._restore_grid_output(empty.copy(), resolved_layout, batch_shape),
            )
        psi_grid, chi_grid = _call_backend(
            self._core.spectogrd_pair,
            psi_2d,
            chi_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian paired spectogrd",
        )
        return (
            self._restore_grid_output(psi_grid, resolved_layout, batch_shape),
            self._restore_grid_output(chi_grid, resolved_layout, batch_shape),
        )

    def specsmooth(
        self,
        datagrid: FloatArray,
        smooth: FloatArray,
        *,
        missing_policy: MissingPolicy | None = None,
        gridfill_kwargs: Mapping[str, Any] | None = None,
    ) -> FloatArray:
        """Apply latitude-dependent spectral smoothing to a packed scalar field."""
        datagrid = self._preprocess_scalar_missing(
            datagrid, "specsmooth", missing_policy, gridfill_kwargs
        )
        resolved_layout, nt, grid_2d, batch_shape = self._prepare_grid_input(
            datagrid, "specsmooth"
        )
        smooth_arr = np.asarray(smooth)
        if smooth_arr.ndim != 1 or smooth_arr.shape[0] != self.nlat:
            raise ValidationError(
                f"smooth must be rank 1 with size {self.nlat}, got shape {smooth_arr.shape}"
            )
        if nt == 0:
            return self._restore_grid_output(grid_2d, resolved_layout, batch_shape)

        spec_2d = _call_backend(
            self._core.grdtospec,
            grid_2d,
            ntrunc=self.max_ntrunc,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian specsmooth grdtospec",
        )
        smoothed_2d = _call_backend(
            _spharm_rs.multsmoothfact,
            spec_2d,
            np.ascontiguousarray(smooth_arr, dtype=grid_2d.dtype),
            operation_name="reduced Gaussian specsmooth multsmoothfact",
        )
        out_2d = _call_backend(
            self._core.spectogrd,
            smoothed_2d,
            south_to_north=self.south_to_north,
            operation_name="reduced Gaussian specsmooth spectogrd",
        )
        return self._restore_grid_output(out_2d, resolved_layout, batch_shape)


class ReducedGaussianTransform(ReducedGaussianSpharmt):
    """Modern C-order reduced-Gaussian transform class (defaults to ``layout="c"``)."""

    def __init__(
        self,
        pl: IntArray,
        rsphere: float = DEFAULT_EARTH_RADIUS,
        legfunc: str = "stored",
        precision: str = "auto",
        layout: str = "c",
        lat_order: str = "auto",
        lat: FloatArray | None = None,
        missing_policy: MissingPolicy = "error",
        gridfill_kwargs: Mapping[str, Any] | None = None,
        max_ntrunc: int | None = None,
    ) -> None:
        super().__init__(
            pl=pl,
            rsphere=rsphere,
            legfunc=legfunc,
            precision=precision,
            layout=layout,
            lat_order=lat_order,
            lat=lat,
            missing_policy=missing_policy,
            gridfill_kwargs=gridfill_kwargs,
            max_ntrunc=max_ntrunc,
        )
