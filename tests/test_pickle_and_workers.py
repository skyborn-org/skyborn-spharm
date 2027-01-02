"""Tests for pickle serialization and scoped Rayon worker pools in skyborn-spharm."""

from __future__ import annotations

import asyncio
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from skybornbackend import _backend_rs as _backend_rs

from skybornspharm import (
    GridFillPlan,
    ReducedGaussianSpharmt,
    ReducedGaussianTransform,
    Spharmt,
    SpharmTransform,
    _spharm_rs,
    get_workers,
    gridfill,
    regrid,
    set_workers,
)


def _sample_full_grid(nlat: int = 16, nlon: int = 32):
    rng = np.random.default_rng(42)
    return rng.standard_normal((2, nlat, nlon))


def _sample_reduced_pl(nlat: int = 16) -> np.ndarray:
    half = nlat // 2
    pl_half = np.array([16 + 4 * i for i in range(half)], dtype=np.int32)
    return np.concatenate([pl_half, pl_half[::-1]])


@pytest.mark.parametrize("protocol", [4, 5])
@pytest.mark.parametrize("gridtype", ["regular", "gaussian"])
@pytest.mark.parametrize("legfunc", ["stored", "computed"])
def test_rust_spharm_core_pickle_roundtrip(protocol: int, gridtype: str, legfunc: str) -> None:
    core = _spharm_rs.RustSpharmCore(32, 16, 6.3712e6, gridtype, legfunc, 10)
    data = _sample_full_grid(16, 32)
    spec_orig = core.grdtospec(data, ntrunc=10)
    assert core.max_ntrunc == 10

    payload = pickle.dumps(core, protocol=protocol)
    # Payload should only contain lightweight constructor parameters, not cached tables.
    assert len(payload) < 512

    restored = pickle.loads(payload)
    assert restored._cached_table_bytes() == 0
    assert restored.nlon == core.nlon
    assert restored.nlat == core.nlat
    assert restored.rsphere == core.rsphere
    assert restored.gridtype == core.gridtype
    assert restored.legfunc == core.legfunc
    assert restored.max_ntrunc == core.max_ntrunc

    spec_rest = restored.grdtospec(data, ntrunc=10)
    np.testing.assert_allclose(spec_rest, spec_orig, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("protocol", [4, 5])
def test_rust_reduced_spharm_core_pickle_roundtrip(protocol: int) -> None:
    pl = _sample_reduced_pl(16)
    core = _spharm_rs.RustReducedSpharmCore(pl, 6.3712e6, "stored")
    rng = np.random.default_rng(7)
    data = rng.standard_normal((2, int(pl.sum())))
    spec_orig = core.grdtospec(data, ntrunc=12)

    payload = pickle.dumps(core, protocol=protocol)
    restored = pickle.loads(payload)
    assert restored.nlat == core.nlat
    assert restored.npoints == core.npoints
    assert restored.rsphere == core.rsphere
    assert restored.legfunc == core.legfunc

    spec_rest = restored.grdtospec(data, ntrunc=12)
    np.testing.assert_allclose(spec_rest, spec_orig, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("protocol", [4, 5])
def test_python_wrappers_pickle_roundtrip(protocol: int) -> None:
    rng = np.random.default_rng(123)
    data_c = rng.standard_normal((2, 16, 32))
    u_c = rng.standard_normal((2, 16, 32))
    v_c = rng.standard_normal((2, 16, 32))

    # Spharmt & SpharmTransform
    for cls in (Spharmt, SpharmTransform):
        sht = cls(32, 16, gridtype="gaussian", max_ntrunc=12)
        spec_orig = sht.grdtospec(data_c)
        vrt_orig, div_orig = sht.getvrtdivspec(u_c, v_c)

        restored = pickle.loads(pickle.dumps(sht, protocol=protocol))
        np.testing.assert_allclose(restored.grdtospec(data_c), spec_orig, rtol=0.0, atol=1e-13)
        vrt_r, div_r = restored.getvrtdivspec(u_c, v_c)
        np.testing.assert_allclose(vrt_r, vrt_orig, rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(div_r, div_orig, rtol=0.0, atol=1e-13)

    # ReducedGaussianSpharmt & ReducedGaussianTransform
    pl = _sample_reduced_pl(16)
    rdata = rng.standard_normal((2, int(pl.sum())))
    for cls in (ReducedGaussianSpharmt, ReducedGaussianTransform):
        rsht = cls(pl)
        spec_orig = rsht.grdtospec(rdata)
        restored = pickle.loads(pickle.dumps(rsht, protocol=protocol))
        np.testing.assert_allclose(restored.grdtospec(rdata), spec_orig, rtol=0.0, atol=1e-13)

    # GridFillPlan (regular PDE, spectral, and reduced Gaussian)
    mask = np.zeros((16, 32), dtype=bool)
    mask[5:9, 10:16] = True
    field = data_c[0].copy()
    field[mask] = np.nan

    for method in ("harmonic", "spectral"):
        plan = GridFillPlan(mask, gridtype="regular", method=method)
        filled_orig = plan.fill(field)
        restored_plan = pickle.loads(pickle.dumps(plan, protocol=protocol))
        filled_rest = restored_plan.fill(field)
        np.testing.assert_allclose(filled_rest, filled_orig, rtol=0.0, atol=1e-12)

    rmask = np.zeros(int(pl.sum()), dtype=bool)
    rmask[20:40] = True
    rfield = rdata[0].copy()
    rfield[rmask] = np.nan
    rplan = GridFillPlan(rmask, pl=pl, method="harmonic")
    rfilled_orig = rplan.fill(rfield)
    rplan_rest = pickle.loads(pickle.dumps(rplan, protocol=protocol))
    np.testing.assert_allclose(rplan_rest.fill(rfield), rfilled_orig, rtol=0.0, atol=1e-12)


def test_unpickle_in_fresh_subprocess() -> None:
    sht = SpharmTransform(32, 16, gridtype="gaussian")
    mask = np.zeros((16, 32), dtype=bool)
    mask[4:8, 8:14] = True
    plan = GridFillPlan(mask, gridtype="regular", method="harmonic")
    payload = pickle.dumps((sht, plan), protocol=5)

    code = (
        "import pickle, sys; "
        "sht, plan = pickle.loads(sys.stdin.buffer.read()); "
        "assert sht.nlon == 32 and sht.nlat == 16; "
        "assert plan.n_missing == 24"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input=payload,
        check=True,
        capture_output=True,
    )
    assert proc.returncode == 0


def test_set_workers_shared_across_spharm_and_backend() -> None:
    backend_active_threads = getattr(_backend_rs, "_active_rayon_threads", None)
    default_n = get_workers()
    assert _spharm_rs._active_rayon_threads() == default_n
    if backend_active_threads is not None:
        assert backend_active_threads() == default_n

    with set_workers(1):
        assert get_workers() == 1
        assert _spharm_rs._active_rayon_threads() == 1
        if backend_active_threads is not None:
            assert backend_active_threads() == 1

        with set_workers(2):
            expected = min(2, max(os.cpu_count() or 1, default_n))
            assert get_workers() == 2
            assert _spharm_rs._active_rayon_threads() == expected
            if backend_active_threads is not None:
                assert backend_active_threads() == expected

        assert _spharm_rs._active_rayon_threads() == 1
        if backend_active_threads is not None:
            assert backend_active_threads() == 1

    assert get_workers() == default_n
    assert _spharm_rs._active_rayon_threads() == default_n
    if backend_active_threads is not None:
        assert backend_active_threads() == default_n


def test_workers_kwarg_on_high_level_transforms() -> None:
    rng = np.random.default_rng(99)
    data = rng.standard_normal((2, 16, 32))
    u = rng.standard_normal((2, 16, 32))
    v = rng.standard_normal((2, 16, 32))

    sht = SpharmTransform(32, 16, gridtype="gaussian")
    spec_ref = sht.grdtospec(data)
    spec_w1 = sht.grdtospec(data, workers=1)
    spec_w2 = sht.grdtospec(data, workers=2)
    np.testing.assert_allclose(spec_w1, spec_ref, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(spec_w2, spec_ref, rtol=0.0, atol=1e-13)

    grid_ref = sht.spectogrd(spec_ref)
    np.testing.assert_allclose(sht.spectogrd(spec_ref, workers=1), grid_ref, rtol=0.0, atol=1e-13)

    vrt_ref, div_ref = sht.getvrtdivspec(u, v)
    vrt_w1, div_w1 = sht.getvrtdivspec(u, v, workers=1)
    np.testing.assert_allclose(vrt_w1, vrt_ref, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(div_w1, div_ref, rtol=0.0, atol=1e-13)

    sht_out = SpharmTransform(24, 12, gridtype="regular")
    rg_ref = regrid(sht, sht_out, data)
    np.testing.assert_allclose(regrid(sht, sht_out, data, workers=1), rg_ref, rtol=0.0, atol=1e-13)

    pl = _sample_reduced_pl(16)
    rdata = rng.standard_normal((2, int(pl.sum())))
    rsht = ReducedGaussianTransform(pl)
    rspec_ref = rsht.grdtospec(rdata)
    np.testing.assert_allclose(rsht.grdtospec(rdata, workers=1), rspec_ref, rtol=0.0, atol=1e-13)

    mask = np.zeros((16, 32), dtype=bool)
    mask[5:9, 10:16] = True
    f = data[0].copy()
    f[mask] = np.nan
    gf_ref = gridfill(f, mask=mask, method="harmonic")
    np.testing.assert_allclose(
        gridfill(f, mask=mask, method="harmonic", workers=1), gf_ref, rtol=0.0, atol=1e-12
    )

    with pytest.raises(ValueError):
        sht.grdtospec(data, workers=0)

    # Thread and async isolation across spharm extension.
    def thread_task(n: int) -> int:
        with set_workers(n):
            time.sleep(0.01)
            return _spharm_rs._active_rayon_threads()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(thread_task, 1)
        f2 = pool.submit(thread_task, 2)
        assert f1.result() == 1
        assert f2.result() == min(2, max(os.cpu_count() or 1, get_workers()))

    async def async_check() -> list[int]:
        async def job(n: int) -> int:
            with set_workers(n):
                await asyncio.sleep(0.01)
                return _spharm_rs._active_rayon_threads()

        return list(await asyncio.gather(job(1), job(2)))

    res = asyncio.run(async_check())
    assert res == [1, min(2, max(os.cpu_count() or 1, get_workers()))]


def test_fallback_set_workers_matches_backend_contract() -> None:
    """Fallback set_workers matches the skybornbackend._workers contract for valid and invalid inputs."""
    code = r"""
import builtins
import os

real_import = builtins.__import__

def block_backend_workers(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "skybornbackend._workers" or (
        name == "skybornbackend" and "_workers" in (fromlist or ())
    ):
        raise ImportError("simulated missing skybornbackend._workers")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = block_backend_workers
try:
    import skybornspharm.spherical_harmonics as sh
finally:
    builtins.__import__ = real_import

try:
    from skybornbackend import get_workers as be_get_workers
    from skybornbackend import set_workers as be_set_workers
except ImportError:
    be_get_workers = None
    be_set_workers = None

if be_set_workers is not None:
    assert sh.set_workers is not be_set_workers

cpus = max(1, os.cpu_count() or 1)
default_n = sh.get_workers()

# Positive integers & reusable context manager
scope = sh.set_workers(2)
be_scope = be_set_workers(2) if be_set_workers is not None else None
for _ in range(2):
    with scope as fb_val:
        assert fb_val == 2
        assert sh.get_workers() == 2
        if be_scope is not None and be_get_workers is not None:
            with be_scope as be_val:
                assert fb_val == be_val == 2
                assert sh.get_workers() == be_get_workers() == 2
assert sh.get_workers() == default_n

# Negative integers (-1, and -2 when cpus >= 2)
neg_cases = [-1] + ([-2] if cpus >= 2 else [])
for neg in neg_cases:
    expected = neg + cpus + 1
    with sh.set_workers(neg) as fb_val:
        assert fb_val == expected
        assert sh.get_workers() == expected
        if be_set_workers is not None and be_get_workers is not None:
            with be_set_workers(neg) as be_val:
                assert fb_val == be_val == expected
                assert sh.get_workers() == be_get_workers() == expected
assert sh.get_workers() == default_n

worker_classes = (sh.set_workers,) + ((be_set_workers,) if be_set_workers is not None else ())

# Invalid inputs: 0 and out-of-range negative -> ValueError
for bad_val in (0, -(cpus + 1)):
    for cls in worker_classes:
        try:
            cls(bad_val)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{cls} did not raise ValueError for {bad_val!r}")

# Invalid types: bool and None -> TypeError
for bad_type in (True, False, None):
    for cls in worker_classes:
        try:
            cls(bad_type)  # type: ignore[arg-type]
        except TypeError:
            pass
        else:
            raise AssertionError(f"{cls} did not raise TypeError for {bad_type!r}")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
