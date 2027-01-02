"""Tests for PEP 561 typing metadata, constructor validation alignment, and deprecation shims."""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pytest

import skybornspharm
from skybornspharm import (
    ReducedGaussianSpharmt,
    ReducedGaussianTransform,
    SpherepackError,
    Spharmt,
    ValidationError,
)
from skybornspharm import spherical_harmonics


def test_typing_metadata_files_present() -> None:
    pkg_dir = pathlib.Path(skybornspharm.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
    assert (pkg_dir / "_spharm_rs.pyi").is_file()


@pytest.mark.parametrize("bad_rsphere", [float("inf"), float("-inf"), float("nan")])
def test_spharmt_non_finite_rsphere_raises_validation_error(bad_rsphere: float) -> None:
    with pytest.raises(ValidationError, match="rsphere"):
        Spharmt(16, 8, rsphere=bad_rsphere)


@pytest.mark.parametrize("bad_rsphere", [float("inf"), float("-inf"), float("nan")])
def test_reduced_gaussian_non_finite_rsphere_raises_validation_error(
    bad_rsphere: float,
) -> None:
    pl = np.array([8, 12, 16, 16, 12, 8], dtype=np.int32)
    with pytest.raises(ValidationError, match="rsphere"):
        ReducedGaussianSpharmt(pl, rsphere=bad_rsphere)


def test_reduced_gaussian_max_ntrunc_validation_and_enforcement() -> None:
    pl = np.array([8, 12, 16, 16, 12, 8], dtype=np.int32)
    nlat = pl.size

    # Default max_ntrunc is nlat - 1
    default_rg = ReducedGaussianSpharmt(pl)
    assert default_rg.max_ntrunc == nlat - 1

    # Invalid max_ntrunc values raise ValidationError
    for bad in (-1, nlat, True, 2.5, "3"):
        with pytest.raises(ValidationError, match="max_ntrunc"):
            ReducedGaussianSpharmt(pl, max_ntrunc=bad)  # type: ignore[arg-type]

    # Valid max_ntrunc is enforced on both ReducedGaussianSpharmt and ReducedGaussianTransform
    for cls in (ReducedGaussianSpharmt, ReducedGaussianTransform):
        rg = cls(pl, max_ntrunc=3)
        assert rg.max_ntrunc == 3
        assert "max_ntrunc=3" in repr(rg)
        with pytest.raises(AttributeError):
            rg.max_ntrunc = 4  # type: ignore[misc]

        rng = np.random.default_rng(42)
        field = rng.standard_normal(rg.npoints)
        spec = rg.grdtospec(field)
        # Default ntrunc is max_ntrunc = 3 => nmdim = (3+1)*(3+2)//2 = 10
        assert spec.shape == (10,)

        # Explicit ntrunc > max_ntrunc raises ValidationError
        with pytest.raises(ValidationError, match="ntrunc"):
            rg.grdtospec(field, ntrunc=4)
        with pytest.raises(ValidationError, match="ntrunc"):
            rg.getvrtdivspec(field, field, ntrunc=4)

        # Synthesis of a spectrum with degree > max_ntrunc raises ValidationError
        too_large_spec = np.zeros((5 * 6) // 2, dtype=np.complex128)  # T4
        with pytest.raises(ValidationError):
            rg.spectogrd(too_large_spec)

        # Synthesis of a spectrum within max_ntrunc succeeds
        reconstructed = rg.spectogrd(spec)
        assert reconstructed.shape == (rg.npoints,)

        # specsmooth respects max_ntrunc without error
        smoothed = rg.specsmooth(field, np.ones(nlat, dtype=np.float64))
        assert smoothed.shape == (rg.npoints,)


def test_spheremack_error_deprecated_and_excluded_from_all() -> None:
    assert "SpheremackError" not in skybornspharm.__all__
    assert "SpheremackError" not in spherical_harmonics.__all__
    assert "SpherepackError" in skybornspharm.__all__
    assert "SpherepackError" in spherical_harmonics.__all__

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        alias_pkg = getattr(skybornspharm, "SpheremackError")
        alias_mod = getattr(spherical_harmonics, "SpheremackError")

    assert alias_pkg is SpherepackError
    assert alias_mod is SpherepackError
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) >= 2
    assert "SpherepackError" in str(dep_warnings[0].message)
