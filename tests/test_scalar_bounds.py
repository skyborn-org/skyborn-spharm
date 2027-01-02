"""Regression tests for checked arithmetic and fallible allocation on scalar PyO3 entry points."""

import pytest

import skybornspharm
import skybornspharm._spharm_rs as spharm_rs
from skybornspharm.spherical_harmonics import SpherepackError


def test_getgeodesicpts_oversized_raises_value_or_memory_error():
    with pytest.raises((ValueError, MemoryError, OverflowError)):
        spharm_rs.ihgeod(10_000_000)

    with pytest.raises(SpherepackError) as exc_info:
        skybornspharm.getgeodesicpts(10_000_000)
    assert isinstance(exc_info.value.__cause__, (ValueError, MemoryError, OverflowError))


def test_legendre_oversized_and_overflow_raises_value_or_memory_error():
    with pytest.raises((ValueError, MemoryError, OverflowError)):
        spharm_rs.getlegfunc(0.0, 10_000_000)

    with pytest.raises((ValueError, MemoryError, OverflowError)):
        spharm_rs.getlegfunc(0.0, (1 << 32) - 1)

    with pytest.raises(SpherepackError) as exc_info:
        skybornspharm.legendre(0.0, 10_000_000)
    assert isinstance(exc_info.value.__cause__, (ValueError, MemoryError, OverflowError))

    with pytest.raises(SpherepackError) as exc_info:
        skybornspharm.legendre(0.0, (1 << 32) - 1)
    assert isinstance(exc_info.value.__cause__, (ValueError, MemoryError, OverflowError))


def test_gaussian_lats_wts_oversized_raises_value_or_memory_error():
    with pytest.raises((ValueError, MemoryError, OverflowError)):
        spharm_rs.gaussian_lats_wts(1 << 40)

    with pytest.raises(SpherepackError) as exc_info:
        skybornspharm.gaussian_lats_wts(1 << 40)
    assert isinstance(exc_info.value.__cause__, (ValueError, MemoryError, OverflowError))


def test_reduced_core_pl_overflow_raises_value_or_overflow_error():
    with pytest.raises((ValueError, OverflowError)):
        spharm_rs.RustReducedSpharmCore([1 << 62] * 4, 6.3712e6, "computed")
