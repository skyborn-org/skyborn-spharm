"""
spharm - Spherical harmonic transforms for atmospheric/oceanic modeling

This module provides Python interfaces to a Pure-Rust SPHEREPACK-compatible
engine for spherical harmonic transforms on the sphere. It is particularly
useful for atmospheric and oceanic modeling applications.

Main classes:
    Spharmt: Main interface for spherical harmonic transforms
    SpharmTransform: Modern C-order alias for Spharmt (defaults to layout="c")
    ReducedGaussianSpharmt: Interface for packed reduced Gaussian transforms
    ReducedGaussianTransform: Modern C-order alias for ReducedGaussianSpharmt

Example:
    >>> from skybornspharm import SpharmTransform
    >>> sht = SpharmTransform(nlon=144, nlat=73)
    >>> spec = sht.grdtospec(data)  # Grid to spectral transform
    >>> data_back = sht.spectogrd(spec)  # Spectral to grid transform
"""

import warnings
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import Any

from .gridfill import GridFillInfo, GridFillPlan, gridfill, gridfill_vector
from .reduced_gaussian import ReducedGaussianSpharmt, ReducedGaussianTransform
from .spherical_harmonics import _WORKERS_VAR as _WORKERS_VAR
from .spherical_harmonics import (
    Spharmt,
    SpharmTransform,
    SpherepackError,
    ValidationError,
    _register_worker_scope_hooks,
    gaussian_lats_wts,
    get_workers,
    getgeodesicpts,
    getspecindx,
    invlap,
    lap,
    legendre,
    regrid,
    set_workers,
    specintrp,
)

__all__ = [
    "__version__",
    "get_workers",
    "set_workers",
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
    "ReducedGaussianSpharmt",
    "ReducedGaussianTransform",
    "gridfill",
    "gridfill_vector",
    "GridFillPlan",
    "GridFillInfo",
]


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


try:
    from ._spharm_rs import (
        __version__,
        _enter_worker_scope,
        _exit_worker_scope,
    )

    _register_worker_scope_hooks(_enter_worker_scope, _exit_worker_scope)
except ImportError:  # pragma: no cover
    try:
        __version__ = _pkg_version("skyborn-spharm")
    except PackageNotFoundError:
        __version__ = "0.0.0+unknown"
__author__ = "Qianye Su"
__license__ = "BSD-3-Clause"
