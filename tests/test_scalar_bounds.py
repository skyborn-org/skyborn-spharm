"""Regression tests for checked arithmetic and fallible allocation on scalar PyO3 entry points."""

import numpy as np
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


def test_full_grid_oversized_broadcast_raises_memory_or_overflow_error():
    core = spharm_rs.RustSpharmCore(8, 4)
    x64 = np.broadcast_to(np.zeros((1, 4, 8), dtype=np.float64), (10**12, 4, 8))
    x32 = np.broadcast_to(np.zeros((1, 4, 8), dtype=np.float32), (10**12, 4, 8))

    with pytest.raises((MemoryError, OverflowError)):
        core.grdtospec(x64)
    with pytest.raises((MemoryError, OverflowError)):
        core.grdtospec(x32)
    with pytest.raises((MemoryError, OverflowError)):
        core.getvrtdivspec(x64, x64)
    with pytest.raises((MemoryError, OverflowError)):
        core.getvrtspec(x64, x64)
    with pytest.raises((MemoryError, OverflowError)):
        core.getdivspec(x64, x64)
    # Mixed float32/float64 promotion path in dispatch_paired_float.
    with pytest.raises((MemoryError, OverflowError)):
        core.getvrtdivspec(x64, x32)
    with pytest.raises((MemoryError, OverflowError)):
        core.getvrtdivspec(x32, x64)
    with pytest.raises((MemoryError, OverflowError)):
        core.getpsichi(x64, x32)
    with pytest.raises((MemoryError, OverflowError)):
        core.getpsi(x64, x32)
    with pytest.raises((MemoryError, OverflowError)):
        core.getchi(x32, x64)


def test_reduced_grid_oversized_broadcast_raises_memory_or_overflow_error():
    rcore = spharm_rs.RustReducedSpharmCore([4, 8, 8, 4])
    rx64 = np.broadcast_to(np.zeros((1, 24), dtype=np.float64), (10**12, 24))
    rx32 = np.broadcast_to(np.zeros((1, 24), dtype=np.float32), (10**12, 24))

    with pytest.raises((MemoryError, OverflowError)):
        rcore.grdtospec(rx64)
    with pytest.raises((MemoryError, OverflowError)):
        rcore.grdtospec(rx32)
    with pytest.raises((MemoryError, OverflowError)):
        rcore.getvrtdivspec(rx64, rx64)
    with pytest.raises((MemoryError, OverflowError)):
        rcore.getvrtspec(rx64, rx64)
    with pytest.raises((MemoryError, OverflowError)):
        rcore.getdivspec(rx64, rx64)
    with pytest.raises((MemoryError, OverflowError)):
        rcore.getvrtdivspec(rx64, rx32)


def test_spectral_ops_and_specintrp_oversized_broadcast_raise_catchable_errors():
    s = np.broadcast_to(np.zeros((1, 10), dtype=np.complex128), (10**12, 10))
    smooth_ok = np.ones(4, dtype=np.float64)

    with pytest.raises((MemoryError, OverflowError)):
        spharm_rs.lap(s, 6371200.0)
    with pytest.raises((MemoryError, OverflowError)):
        spharm_rs.invlap(s, 6371200.0)
    with pytest.raises((MemoryError, OverflowError)):
        spharm_rs.multsmoothfact(s, smooth_ok)

    # Oversized broadcast smooth with a small valid dataspec only copies ntrunc + 1 prefix elements.
    small_spec = np.ones(10, dtype=np.complex128)
    huge_smooth = np.broadcast_to(np.array([2.0], dtype=np.float64), (10**12,))
    smoothed = spharm_rs.multsmoothfact(small_spec, huge_smooth)
    np.testing.assert_allclose(smoothed, 2.0 * small_spec)

    # specintrp validates length mismatch before copying non-contiguous arrays.
    huge_spec_1d = np.broadcast_to(np.array([1.0 + 0.0j], dtype=np.complex128), (10**12,))
    small_leg = np.ones(10, dtype=np.float64)
    with pytest.raises(ValueError):
        spharm_rs.specintrp(0.0, huge_spec_1d, small_leg)

    # Matching huge triangular 1-D broadcast arrays fail fallibly with MemoryError or OverflowError.
    # ntrunc = 1_414_213 => nmdim = (ntrunc + 1) * (ntrunc + 2) // 2 = 1_000_000_540_491.
    huge_nmdim = 1_414_214 * 1_414_215 // 2
    huge_tri_spec = np.broadcast_to(np.array([0.0 + 0.0j], dtype=np.complex128), (huge_nmdim,))
    huge_tri_leg = np.broadcast_to(np.array([0.0], dtype=np.float64), (huge_nmdim,))
    with pytest.raises((MemoryError, OverflowError)):
        spharm_rs.specintrp(0.0, huge_tri_spec, huge_tri_leg)


def test_reduced_core_oversized_pl_rejects_immediately_with_value_error():
    pl_i32 = np.broadcast_to(np.array([4], dtype=np.int32), (10**11,))
    with pytest.raises(ValueError):
        spharm_rs.RustReducedSpharmCore(pl_i32)

    pl_i64 = np.broadcast_to(np.array([4], dtype=np.int64), (10**11,))
    with pytest.raises(ValueError):
        spharm_rs.RustReducedSpharmCore(pl_i64)

    pl_u32 = np.broadcast_to(np.array([4], dtype=np.uint32), (10**11,))
    with pytest.raises(ValueError):
        spharm_rs.RustReducedSpharmCore(pl_u32)

    with pytest.raises(ValueError):
        spharm_rs.RustReducedSpharmCore(range(4, 10**11))

    # Unbounded generator without __len__ stops at MAX_REDUCED_NLAT instead of exhausting memory.
    with pytest.raises(ValueError):
        spharm_rs.RustReducedSpharmCore(4 for _ in range(100_000))
