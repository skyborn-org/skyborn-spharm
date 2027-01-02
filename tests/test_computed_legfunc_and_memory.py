"""Tests for on-the-fly legfunc='computed', Gaussian weight fusion, and max_ntrunc memory bounds."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from skybornspharm import Spharmt, SpharmTransform, ValidationError, regrid


def _tol(dtype: np.dtype, scale: float = 1.0) -> tuple[float, float]:
    if np.dtype(dtype) == np.float32:
        return 5e-4 * scale, 5e-4 * scale
    return 1e-11 * scale, 1e-11 * scale


def _assert_close(
    actual: np.ndarray, expected: np.ndarray, dtype: np.dtype, scale: float = 1.0
) -> None:
    rtol, atol = _tol(dtype, scale=scale)
    mag = max(1.0, float(np.max(np.abs(expected))) if expected.size else 1.0)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * mag)


@pytest.mark.parametrize("gridtype", ["gaussian", "regular"])
@pytest.mark.parametrize("shape", [(32, 64), (33, 64), (48, 96), (49, 96)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nt", [1, 6])
@pytest.mark.parametrize("lat_order", ["north_to_south", "south_to_north"])
def test_computed_matches_stored_all_transforms(
    gridtype: str,
    shape: tuple[int, int],
    dtype: np.dtype,
    nt: int,
    lat_order: str,
) -> None:
    """Verify computed legfunc matches stored across scalar, vector, gradient, and regrid APIs."""
    nlat, nlon = shape
    rng = np.random.default_rng(
        1000 + nlat * 13 + nlon + nt + (1 if gridtype == "gaussian" else 0)
    )

    stored = Spharmt(
        nlon,
        nlat,
        gridtype=gridtype,
        legfunc="stored",
        layout="c",
        lat_order=lat_order,
    )
    computed = Spharmt(
        nlon,
        nlat,
        gridtype=gridtype,
        legfunc="computed",
        layout="c",
        lat_order=lat_order,
    )

    grid_shape = (nlat, nlon) if nt == 1 else (nt, nlat, nlon)
    raw_s = rng.standard_normal(grid_shape).astype(dtype)
    raw_s2 = rng.standard_normal(grid_shape).astype(dtype)
    raw_u = rng.standard_normal(grid_shape).astype(dtype)
    raw_v = rng.standard_normal(grid_shape).astype(dtype)

    # Filter grid fields to band-limited fields so transforms and gradients are well-conditioned.
    ntrunc_full = nlat - 1
    ntrunc_mid = max(1, nlat // 2)
    trunc_list = [0, ntrunc_mid, ntrunc_full]

    for ntrunc in trunc_list:
        s_ref = stored.grdtospec(raw_s, ntrunc=ntrunc)
        s_cmp = computed.grdtospec(raw_s, ntrunc=ntrunc)
        _assert_close(s_cmp, s_ref, dtype)

        g_ref = stored.spectogrd(s_ref)
        g_cmp = computed.spectogrd(s_cmp)
        _assert_close(g_cmp, g_ref, dtype)

        s2_ref = stored.grdtospec(raw_s2, ntrunc=ntrunc)
        s2_cmp = computed.grdtospec(raw_s2, ntrunc=ntrunc)
        pa_ref, pb_ref = stored._spectogrd_pair(s_ref, s2_ref)
        pa_cmp, pb_cmp = computed._spectogrd_pair(s_cmp, s2_cmp)
        _assert_close(pa_cmp, pa_ref, dtype)
        _assert_close(pb_cmp, pb_ref, dtype)

        vrt_ref, div_ref = stored.getvrtdivspec(raw_u, raw_v, ntrunc=ntrunc)
        vrt_cmp, div_cmp = computed.getvrtdivspec(raw_u, raw_v, ntrunc=ntrunc)
        _assert_close(vrt_cmp, vrt_ref, dtype, scale=10.0)
        _assert_close(div_cmp, div_ref, dtype, scale=10.0)

        vrt_only_ref = stored.getvrtspec(raw_u, raw_v, ntrunc=ntrunc)
        vrt_only_cmp = computed.getvrtspec(raw_u, raw_v, ntrunc=ntrunc)
        _assert_close(vrt_only_cmp, vrt_only_ref, dtype, scale=10.0)

        div_only_ref = stored.getdivspec(raw_u, raw_v, ntrunc=ntrunc)
        div_only_cmp = computed.getdivspec(raw_u, raw_v, ntrunc=ntrunc)
        _assert_close(div_only_cmp, div_only_ref, dtype, scale=10.0)

        u_ref, v_ref = stored.getuv(vrt_ref, div_ref)
        u_cmp, v_cmp = computed.getuv(vrt_cmp, div_cmp)
        _assert_close(u_cmp, u_ref, dtype, scale=10.0)
        _assert_close(v_cmp, v_ref, dtype, scale=10.0)

        gu_ref, gv_ref = stored.getgrad(s_ref)
        gu_cmp, gv_cmp = computed.getgrad(s_cmp)
        _assert_close(gu_cmp, gu_ref, dtype, scale=10.0)
        _assert_close(gv_cmp, gv_ref, dtype, scale=10.0)

        gau_ref, gav_ref, gbu_ref, gbv_ref = stored.getgrad_pair(s_ref, s2_ref)
        gau_cmp, gav_cmp, gbu_cmp, gbv_cmp = computed.getgrad_pair(s_cmp, s2_cmp)
        _assert_close(gau_cmp, gau_ref, dtype, scale=10.0)
        _assert_close(gav_cmp, gav_ref, dtype, scale=10.0)
        _assert_close(gbu_cmp, gbu_ref, dtype, scale=10.0)
        _assert_close(gbv_cmp, gbv_ref, dtype, scale=10.0)

        psi_ref, chi_ref = stored.getpsichi(raw_u, raw_v, ntrunc=ntrunc)
        psi_cmp, chi_cmp = computed.getpsichi(raw_u, raw_v, ntrunc=ntrunc)
        _assert_close(psi_cmp, psi_ref, dtype, scale=10.0)
        _assert_close(chi_cmp, chi_ref, dtype, scale=10.0)

        psi_s_ref = stored.getpsi(raw_u, raw_v, ntrunc=ntrunc)
        psi_s_cmp = computed.getpsi(raw_u, raw_v, ntrunc=ntrunc)
        _assert_close(psi_s_cmp, psi_s_ref, dtype, scale=10.0)

        chi_s_ref = stored.getchi(raw_u, raw_v, ntrunc=ntrunc)
        chi_s_cmp = computed.getchi(raw_u, raw_v, ntrunc=ntrunc)
        _assert_close(chi_s_cmp, chi_s_ref, dtype, scale=10.0)

        ilap_ref = stored.invlapspec(s_ref)
        ilap_cmp = computed.invlapspec(s_cmp)
        _assert_close(ilap_cmp, ilap_ref, dtype)

    # Full-truncation specsmooth and regrid parity.
    smooth = np.linspace(1.0, 0.2, nlat, dtype=dtype)
    sm_ref = stored.specsmooth(raw_s, smooth)
    sm_cmp = computed.specsmooth(raw_s, smooth)
    _assert_close(sm_cmp, sm_ref, dtype)

    out_stored = Spharmt(
        nlon + 8,
        nlat + 4,
        gridtype=gridtype,
        legfunc="stored",
        layout="c",
        lat_order=lat_order,
    )
    out_computed = Spharmt(
        nlon + 8,
        nlat + 4,
        gridtype=gridtype,
        legfunc="computed",
        layout="c",
        lat_order=lat_order,
    )
    rg_ref = regrid(stored, out_stored, raw_s)
    rg_cmp = regrid(computed, out_computed, raw_s)
    _assert_close(rg_cmp, rg_ref, dtype)

    assert computed._core._cached_table_bytes() == 0
    assert out_computed._core._cached_table_bytes() == 0


@pytest.mark.parametrize("gridtype", ["gaussian", "regular"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_computed_single_component_getuv_and_zero_table_retention(
    gridtype: str,
    dtype: np.dtype,
) -> None:
    """Verify single-component getuv paths and zero table retention across both dtypes."""
    nlat, nlon = 33, 64
    rng = np.random.default_rng(2026)
    stored = Spharmt(nlon, nlat, gridtype=gridtype, legfunc="stored", layout="c")
    computed = Spharmt(nlon, nlat, gridtype=gridtype, legfunc="computed", layout="c")

    u = rng.standard_normal((2, nlat, nlon)).astype(dtype)
    v = rng.standard_normal((2, nlat, nlon)).astype(dtype)
    vrt, div = stored.getvrtdivspec(u, v, ntrunc=20)

    u_d_ref, v_d_ref = stored._getuv_spec_component(div, "div", "test_div")
    u_d_cmp, v_d_cmp = computed._getuv_spec_component(div, "div", "test_div")
    _assert_close(u_d_cmp, u_d_ref, dtype, scale=10.0)
    _assert_close(v_d_cmp, v_d_ref, dtype, scale=10.0)

    u_v_ref, v_v_ref = stored._getuv_spec_component(vrt, "vrt", "test_vrt")
    u_v_cmp, v_v_cmp = computed._getuv_spec_component(vrt, "vrt", "test_vrt")
    _assert_close(u_v_cmp, u_v_ref, dtype, scale=10.0)
    _assert_close(v_v_cmp, v_v_ref, dtype, scale=10.0)

    assert computed._core._cached_table_bytes() == 0


@pytest.mark.parametrize("gridtype", ["gaussian", "regular"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_high_degree_polar_xnumber_stability(gridtype: str, dtype: np.dtype) -> None:
    """Verify X-number polar stability and stored parity at nlat=256, nlon=512, ntrunc=255."""
    nlat, nlon, ntrunc = 256, 512, 255
    rng = np.random.default_rng(777)

    stored = Spharmt(nlon, nlat, gridtype=gridtype, legfunc="stored", layout="c")
    computed = Spharmt(nlon, nlat, gridtype=gridtype, legfunc="computed", layout="c")

    # Band-limited smooth scalar and vector fields via spectral synthesis -> analysis roundtrip.
    nmdim = (ntrunc + 1) * (ntrunc + 2) // 2
    cdtype = np.complex64 if dtype == np.float32 else np.complex128
    indxm, indxn = np.zeros(nmdim), np.zeros(nmdim)
    pos = 0
    for m in range(ntrunc + 1):
        cnt = ntrunc + 1 - m
        indxm[pos : pos + cnt] = m
        indxn[pos : pos + cnt] = np.arange(m, ntrunc + 1)
        pos += cnt

    decay = (1.0 / (1.0 + (indxn / 40.0) ** 2)).astype(dtype)
    spec = (
        (rng.standard_normal(nmdim) + 1j * rng.standard_normal(nmdim)) * decay
    ).astype(cdtype)
    spec[indxm == 0] = spec[indxm == 0].real
    if gridtype == "regular":
        spec[(indxn == nlat - 1) & (indxm.astype(int) % 2 == 1)] = 0.0

    vrt_spec = (
        (rng.standard_normal(nmdim) + 1j * rng.standard_normal(nmdim)) * decay * 1e-5
    ).astype(cdtype)
    div_spec = (
        (rng.standard_normal(nmdim) + 1j * rng.standard_normal(nmdim)) * decay * 1e-5
    ).astype(cdtype)
    vrt_spec[indxm == 0] = vrt_spec[indxm == 0].real
    div_spec[indxm == 0] = div_spec[indxm == 0].real
    vrt_spec[indxn == 0] = 0.0
    div_spec[indxn == 0] = 0.0
    vrt_spec[(indxn == nlat - 1) & (indxm.astype(int) % 2 == 0)] = 0.0
    div_spec[(indxn == nlat - 1) & (indxm.astype(int) % 2 == 0)] = 0.0

    g_ref = stored.spectogrd(spec)
    g_cmp = computed.spectogrd(spec)
    assert np.isfinite(g_cmp).all()
    _assert_close(g_cmp, g_ref, dtype, scale=5.0)

    s_rt_ref = stored.grdtospec(g_ref, ntrunc=ntrunc)
    s_rt_cmp = computed.grdtospec(g_cmp, ntrunc=ntrunc)
    assert np.isfinite(s_rt_cmp).all()
    _assert_close(s_rt_cmp, s_rt_ref, dtype, scale=5.0)

    u_ref, v_ref = stored.getuv(vrt_spec, div_spec)
    u_cmp, v_cmp = computed.getuv(vrt_spec, div_spec)
    assert np.isfinite(u_cmp).all() and np.isfinite(v_cmp).all()
    _assert_close(u_cmp, u_ref, dtype, scale=20.0)
    _assert_close(v_cmp, v_ref, dtype, scale=20.0)

    vrt_rt_ref, div_rt_ref = stored.getvrtdivspec(u_ref, v_ref, ntrunc=ntrunc)
    vrt_rt_cmp, div_rt_cmp = computed.getvrtdivspec(u_cmp, v_cmp, ntrunc=ntrunc)
    assert np.isfinite(vrt_rt_cmp).all() and np.isfinite(div_rt_cmp).all()
    _assert_close(vrt_rt_cmp, vrt_rt_ref, dtype, scale=20.0)
    _assert_close(div_rt_cmp, div_rt_ref, dtype, scale=20.0)

    assert computed._core._cached_table_bytes() == 0


def test_max_ntrunc_validation_memory_reduction_and_lazy_growth() -> None:
    """Verify max_ntrunc validation, read-only enforcement, repr, and memory savings."""
    nlat, nlon = 64, 128

    with pytest.raises(ValidationError):
        Spharmt(nlon, nlat, max_ntrunc=-1)
    with pytest.raises(ValidationError):
        Spharmt(nlon, nlat, max_ntrunc=nlat)
    with pytest.raises(ValidationError):
        Spharmt(nlon, nlat, max_ntrunc=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Spharmt(nlon, nlat, max_ntrunc=31.5)  # type: ignore[arg-type]

    s_default = Spharmt(nlon, nlat, gridtype="gaussian", legfunc="stored")
    assert s_default.max_ntrunc == nlat - 1
    assert "max_ntrunc=" not in repr(s_default)

    s_bounded = SpharmTransform(
        nlon, nlat, gridtype="gaussian", legfunc="stored", max_ntrunc=31
    )
    assert s_bounded.max_ntrunc == 31
    assert s_bounded._core.max_ntrunc == 31
    assert "max_ntrunc=31" in repr(s_bounded)

    with pytest.raises(AttributeError):
        s_bounded.max_ntrunc = 15  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del s_bounded.max_ntrunc

    rng = np.random.default_rng(42)
    field = rng.standard_normal((nlat, nlon))
    u = rng.standard_normal((nlat, nlon))
    v = rng.standard_normal((nlat, nlon))

    # Default ntrunc=None resolves to max_ntrunc (31).
    spec_31 = s_bounded.grdtospec(field)
    assert spec_31.shape == ((31 + 1) * (31 + 2) // 2,)
    vrt_31, div_31 = s_bounded.getvrtdivspec(u, v)
    assert vrt_31.shape == spec_31.shape
    assert div_31.shape == spec_31.shape

    # Exceeding max_ntrunc raises ValidationError on analysis and synthesis.
    with pytest.raises(ValidationError):
        s_bounded.grdtospec(field, ntrunc=32)
    with pytest.raises(ValidationError):
        s_bounded.getvrtdivspec(u, v, ntrunc=32)
    over_spec = s_default.grdtospec(field, ntrunc=32)
    with pytest.raises(ValidationError):
        s_bounded.spectogrd(over_spec)

    # Regrid respects min(grdout.max_ntrunc, grdin.max_ntrunc).
    out_20 = Spharmt(nlon, nlat, gridtype="gaussian", legfunc="computed", max_ntrunc=20)
    rg = regrid(s_bounded, out_20, field)
    assert rg.shape == (nlat, nlon)

    # Bounded stored tables use substantially less memory than full nlat - 1 tables.
    s_default.grdtospec(field)
    s_default.getvrtdivspec(u, v)
    assert (
        s_bounded._core._cached_table_bytes()
        < 0.6 * s_default._core._cached_table_bytes()
    )

    # Gaussian stored tables omit Z/ZV/ZW, so they use less memory than Regular stored tables.
    s_reg = Spharmt(nlon, nlat, gridtype="regular", legfunc="stored", max_ntrunc=31)
    s_reg.grdtospec(field)
    s_reg.getvrtdivspec(u, v)
    assert (
        s_bounded._core._cached_table_bytes() < 0.7 * s_reg._core._cached_table_bytes()
    )

    # Lazy table growth: ntrunc=15 -> ntrunc=45 grows cached_table_bytes strictly.
    s_lazy = Spharmt(nlon, nlat, gridtype="gaussian", legfunc="stored")
    assert s_lazy._core._cached_table_bytes() == 0
    s_lazy.grdtospec(field, ntrunc=15)
    bytes_15 = s_lazy._core._cached_table_bytes()
    assert bytes_15 > 0
    s_lazy.grdtospec(field, ntrunc=45)
    bytes_45 = s_lazy._core._cached_table_bytes()
    assert bytes_45 > bytes_15


@pytest.mark.parametrize("gridtype", ["gaussian", "regular"])
@pytest.mark.parametrize("legfunc", ["computed", "stored"])
def test_concurrent_cold_start_and_lazy_growth(gridtype: str, legfunc: str) -> None:
    """Verify thread safety under concurrent cold-start and lazy table growth."""
    nlat, nlon = 64, 128
    sht = Spharmt(nlon, nlat, gridtype=gridtype, legfunc=legfunc, layout="c")
    ref = Spharmt(nlon, nlat, gridtype=gridtype, legfunc="stored", layout="c")

    rng = np.random.default_rng(909)
    field = rng.standard_normal((nlat, nlon))
    u = rng.standard_normal((nlat, nlon))
    v = rng.standard_normal((nlat, nlon))

    expected_s15 = ref.grdtospec(field, ntrunc=15)
    expected_s45 = ref.grdtospec(field, ntrunc=45)
    expected_v15, expected_d15 = ref.getvrtdivspec(u, v, ntrunc=15)
    expected_v45, expected_d45 = ref.getvrtdivspec(u, v, ntrunc=45)

    def worker(idx: int) -> None:
        trunc = 15 if idx % 2 == 0 else 45
        s = sht.grdtospec(field, ntrunc=trunc)
        g = sht.spectogrd(s)
        vrt, div = sht.getvrtdivspec(u, v, ntrunc=trunc)
        ug, vg = sht.getuv(vrt, div)
        assert np.isfinite(g).all() and np.isfinite(ug).all() and np.isfinite(vg).all()
        if trunc == 15:
            _assert_close(s, expected_s15, np.float64)
            _assert_close(vrt, expected_v15, np.float64, scale=10.0)
            _assert_close(div, expected_d15, np.float64, scale=10.0)
        else:
            _assert_close(s, expected_s45, np.float64)
            _assert_close(vrt, expected_v45, np.float64, scale=10.0)
            _assert_close(div, expected_d45, np.float64, scale=10.0)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(16)))

    if legfunc == "computed":
        assert sht._core._cached_table_bytes() == 0
    else:
        assert sht._core._cached_table_bytes() > 0


def test_grid_dimension_and_plane_bounds() -> None:
    """Verify upper bounds on nlon, nlat, and nlat * nlon in Spharmt and RustSpharmCore."""
    from skybornspharm import _spharm_rs
    from skybornspharm.spherical_harmonics import (
        MAX_GRID_POINTS,
        MAX_NLAT,
        MAX_NLON,
    )

    # Legitimate high-resolution grids (T1279 and 4 km global) remain accepted.
    t1279 = Spharmt(nlon=2560, nlat=1280, gridtype="gaussian", legfunc="computed", max_ntrunc=0)
    assert t1279.nlon == 2560 and t1279.nlat == 1280

    global_4km = Spharmt(
        nlon=10_000, nlat=5_000, gridtype="regular", legfunc="computed", max_ntrunc=0
    )
    assert global_4km.nlon == 10_000 and global_4km.nlat == 5_000

    invalid_cases = [
        (MAX_NLON + 1, 4, "nlon must be <="),
        (8, MAX_NLAT + 1, "nlat must be <="),
        (10_000_000, 10_000_000, "nlon must be <="),
        (MAX_NLON, MAX_NLAT, f"<= {MAX_GRID_POINTS}"),
    ]
    for nlon, nlat, pattern in invalid_cases:
        with pytest.raises(ValidationError, match=pattern):
            Spharmt(nlon=nlon, nlat=nlat, legfunc="computed", max_ntrunc=0)
        with pytest.raises(ValueError, match=pattern):
            _spharm_rs.RustSpharmCore(
                nlon, nlat, 6371200.0, "regular", "computed", max_ntrunc=0
            )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("huge_nt", [10**14, 1 << 58])
def test_synthesis_fallible_output_allocation(dtype: type, huge_nt: int) -> None:
    """Verify oversized synthesis outputs raise MemoryError or OverflowError instead of aborting."""
    sht = Spharmt(nlon=8, nlat=4, legfunc="computed", max_ntrunc=0, layout="c")
    spec = np.broadcast_to(np.zeros((1, 1), dtype=dtype), (huge_nt, 1))

    with pytest.raises((MemoryError, OverflowError)):
        sht._core.spectogrd(spec)
    with pytest.raises((MemoryError, OverflowError)):
        sht._core.getuv(spec, spec)
    with pytest.raises((MemoryError, OverflowError)):
        sht._core.getgrad(spec)
    with pytest.raises((MemoryError, OverflowError)):
        sht._core.getgrad_pair(spec, spec)

    with pytest.raises((MemoryError, OverflowError)):
        sht.spectogrd(spec)
    with pytest.raises((MemoryError, OverflowError)):
        sht.getuv(spec, spec)
    with pytest.raises((MemoryError, OverflowError)):
        sht.getgrad(spec)
    with pytest.raises((MemoryError, OverflowError)):
        sht.getgrad_pair(spec, spec)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_regular_computed_multitile_matches_stored_and_zero_table_bytes(
    dtype: np.dtype,
) -> None:
    """Verify multi-tile regular-grid computed scalar/vector batches match stored with zero cached tables."""
    # At nlat=256, nlon=512 in f64, nt=34 exceeds both the old compute_tile_size cap and the 64 MiB
    # compact vector Fourier budget, exercising the single-pass multi-tile regular OTF path.
    nlat, nlon, nt = 256, 512, 34
    ntrunc = nlat - 1
    rng = np.random.default_rng(202612)

    stored = Spharmt(nlon, nlat, gridtype="regular", legfunc="stored", layout="c")
    computed = Spharmt(nlon, nlat, gridtype="regular", legfunc="computed", layout="c")

    s_grid = rng.standard_normal((nt, nlat, nlon)).astype(dtype)
    u_grid = rng.standard_normal((nt, nlat, nlon)).astype(dtype)
    v_grid = rng.standard_normal((nt, nlat, nlon)).astype(dtype)

    s_ref = stored.grdtospec(s_grid, ntrunc=ntrunc)
    s_cmp = computed.grdtospec(s_grid, ntrunc=ntrunc)
    _assert_close(s_cmp, s_ref, dtype)

    vrt_ref, div_ref = stored.getvrtdivspec(u_grid, v_grid, ntrunc=ntrunc)
    vrt_cmp, div_cmp = computed.getvrtdivspec(u_grid, v_grid, ntrunc=ntrunc)
    _assert_close(vrt_cmp, vrt_ref, dtype, scale=10.0)
    _assert_close(div_cmp, div_ref, dtype, scale=10.0)

    vrt_only_ref = stored.getvrtspec(u_grid, v_grid, ntrunc=ntrunc)
    vrt_only_cmp = computed.getvrtspec(u_grid, v_grid, ntrunc=ntrunc)
    _assert_close(vrt_only_cmp, vrt_only_ref, dtype, scale=10.0)

    div_only_ref = stored.getdivspec(u_grid, v_grid, ntrunc=ntrunc)
    div_only_cmp = computed.getdivspec(u_grid, v_grid, ntrunc=ntrunc)
    _assert_close(div_only_cmp, div_only_ref, dtype, scale=10.0)

    assert computed._core._cached_table_bytes() == 0
