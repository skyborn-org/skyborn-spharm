"""Comprehensive tests for skyborn-spharm gridfill integration and real uwnd/vwnd validation."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

if importlib.util.find_spec("skybornspharm") is None:
    src_path = str(Path(__file__).parent.parent / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

from skybornspharm import (
    GridFillInfo,
    GridFillPlan,
    ReducedGaussianTransform,
    SpharmTransform,
    ValidationError,
    gaussian_lats_wts,
    gridfill,
    gridfill_vector,
    invlap,
    lap,
)

_DEFAULT_WINDSPHARM_ROOT = (
    Path(__file__).resolve().parents[2] / "Skyborn" / "src" / "skyborn" / "windspharm"
)
SKYBORN_WINDSPHARM_ROOT = Path(
    os.environ.get("SKYBORN_WINDSPHARM_ROOT", str(_DEFAULT_WINDSPHARM_ROOT))
)
REG_U_PATH = SKYBORN_WINDSPHARM_ROOT / "tests/data/regular/uwnd.ref.npy"
REG_V_PATH = SKYBORN_WINDSPHARM_ROOT / "tests/data/regular/vwnd.ref.npy"
GAUSS_U_PATH = SKYBORN_WINDSPHARM_ROOT / "tests/data/gaussian/uwnd.ref.npy"
GAUSS_V_PATH = SKYBORN_WINDSPHARM_ROOT / "tests/data/gaussian/vwnd.ref.npy"
MEAN_U_NC = SKYBORN_WINDSPHARM_ROOT / "examples/example_data/uwnd_mean.nc"
MEAN_V_NC = SKYBORN_WINDSPHARM_ROOT / "examples/example_data/vwnd_mean.nc"

ALL_SIX_METHODS = ("harmonic", "biharmonic", "blend", "screened", "spectral", "poisson")
REDUCED_FIVE_METHODS = ("harmonic", "biharmonic", "blend", "screened", "spectral")


def _require_path(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"External Skyborn dataset not present locally: {path}")
    return path


def _load_nc_pair(u_path: Path, v_path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        import xarray as xr

        with xr.open_dataset(u_path) as dsu, xr.open_dataset(v_path) as dsv:
            return dsu["uwnd"].values.copy(), dsv["vwnd"].values.copy()
    except Exception:
        from scipy.io import netcdf_file

        with netcdf_file(str(u_path), "r") as fu, netcdf_file(str(v_path), "r") as fv:
            return np.array(fu.variables["uwnd"].data), np.array(fv.variables["vwnd"].data)


def _realistic_wind_masks(nlat: int, nlon: int, *, n2s: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Build polar cap + continental gaps + mismatched u/v pocket masks."""
    mask_common = np.zeros((nlat, nlon), dtype=bool)
    # Polar caps (~|lat| >= 77.5 deg)
    cap = max(3, nlat // 14)
    mask_common[:cap, :] = True
    mask_common[-cap:, :] = True
    # Continental gap 1 (Eurasia/Africa-like)
    mask_common[int(0.18 * nlat) : int(0.45 * nlat), int(0.10 * nlon) : int(0.38 * nlon)] = True
    # Continental gap 2 (Americas-like)
    mask_common[int(0.48 * nlat) : int(0.75 * nlat), int(0.65 * nlon) : int(0.84 * nlon)] = True

    mask_u = mask_common.copy()
    mask_v = mask_common.copy()
    # Mismatched u-only & v-only pockets
    mask_u[int(0.30 * nlat) : int(0.36 * nlat), int(0.48 * nlon) : int(0.55 * nlon)] = True
    mask_v[int(0.55 * nlat) : int(0.62 * nlat), int(0.45 * nlon) : int(0.52 * nlon)] = True
    if not n2s:
        mask_u = mask_u[::-1, :].copy()
        mask_v = mask_v[::-1, :].copy()
    return mask_u, mask_v


def _make_reduced_pl(nlat: int) -> np.ndarray:
    """Create a realistic O-style / ECMWF-style reduced Gaussian pl[j] for nlat=72."""
    half = nlat // 2
    pl_half = np.array(
        [max(20, min(144, 20 + 4 * j)) for j in range(half)],
        dtype=np.int32,
    )
    if nlat % 2 == 1:
        return np.concatenate([pl_half, [144], pl_half[::-1]])
    return np.concatenate([pl_half, pl_half[::-1]])


def _reduced_mask_from_lat_lon(pl: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nlat = len(pl)
    lats_deg, _ = gaussian_lats_wts(nlat)
    lat_pts = []
    lon_pts = []
    for lat_v, m in zip(lats_deg, pl):
        lat_pts.append(np.full(int(m), lat_v))
        lon_pts.append(np.linspace(0.0, 360.0, int(m), endpoint=False))
    lat_flat = np.concatenate(lat_pts)
    lon_flat = np.concatenate(lon_pts)

    common = (np.abs(lat_flat) >= 77.5) | (
        (lat_flat >= 15.0) & (lat_flat <= 50.0) & (lon_flat >= 35.0) & (lon_flat <= 135.0)
    ) | (
        (lat_flat >= -40.0) & (lat_flat <= -10.0) & (lon_flat >= 285.0) & (lon_flat <= 325.0)
    )
    mask_u = common | ((lat_flat >= 0.0) & (lat_flat <= 15.0) & (lon_flat >= 180.0) & (lon_flat <= 210.0))
    mask_v = common | ((lat_flat >= -20.0) & (lat_flat <= -5.0) & (lon_flat >= 170.0) & (lon_flat <= 200.0))
    return mask_u, mask_v, lat_flat, lon_flat


def _smooth_field(nlat: int, nlon: int, *, pole_free: bool = False, scale: float = 10.0, offset: float = 280.0) -> tuple[np.ndarray, np.ndarray]:
    if pole_free:
        lat = np.linspace(-89.5, 89.5, nlat)
    else:
        lat = np.linspace(90.0, -90.0, nlat)
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False)
    phi = np.deg2rad(lat)[:, None]
    lam = np.deg2rad(lon)[None, :]
    field = offset + scale * (
        np.cos(phi) * (1.2 * np.cos(lam) + 0.6 * np.sin(2.0 * lam))
        + 0.7 * np.sin(2.0 * phi) * np.cos(3.0 * lam - 0.5)
        + 0.4 * np.sin(phi)
    )
    return field, lat


# ---------------------------------------------------------------------------
# 1. Core API, 4 Grid Geometries, All 6 Methods, Layouts & Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ALL_SIX_METHODS)
@pytest.mark.parametrize("gridtype", ["regular", "gaussian"])
def test_gridfill_scalar_all_methods_regular_and_gaussian(method, gridtype):
    nlat, nlon = (25, 48) if gridtype == "regular" else (24, 48)
    sht = SpharmTransform(nlon, nlat, gridtype=gridtype)
    if gridtype == "gaussian":
        lat, _ = gaussian_lats_wts(nlat)
    else:
        lat = np.linspace(90.0, -90.0, nlat)
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False)
    phi = np.deg2rad(lat)[:, None]
    lam = np.deg2rad(lon)[None, :]
    truth = 280.0 + 14.0 * (np.cos(phi) * np.cos(lam) + 0.6 * np.sin(2.0 * phi) * np.sin(2.0 * lam))

    mask_u, _ = _realistic_wind_masks(nlat, nlon)
    masked = truth.copy()
    masked[mask_u] = np.nan
    original_snapshot = masked.copy()

    filled, info = gridfill(
        masked,
        gridtype=gridtype,
        method=method,
        return_info=True,
    )
    assert isinstance(info, GridFillInfo)
    assert info.method == method
    assert info.n_missing == int(mask_u.sum())
    assert np.isnan(original_snapshot).sum() == int(mask_u.sum())
    assert np.array_equal(np.isnan(masked), np.isnan(original_snapshot))  # inplace=False default
    assert np.all(np.isfinite(filled))
    # Valid points untouched
    assert np.allclose(filled[~mask_u], truth[~mask_u], atol=1e-12)

    # Instance method equivalence
    filled_inst = sht.fill_missing(masked, method=method)
    assert np.allclose(filled_inst, filled, atol=1e-10)


def test_gridfill_pole_free_regular_and_validation_errors():
    nlat, nlon = 36, 72
    truth, lat = _smooth_field(nlat, nlon, pole_free=True, scale=12.0, offset=275.0)
    mask, _ = _realistic_wind_masks(nlat, nlon)
    masked = truth.copy()
    masked[mask] = np.nan

    for method in ("harmonic", "biharmonic", "blend", "screened", "poisson"):
        out, info = gridfill(
            masked, gridtype="regular", lat=lat, method=method, return_info=True
        )
        assert np.all(np.isfinite(out))
        assert info.n_missing == int(mask.sum())

    # Spectral method MUST reject pole-free regular grid with ValidationError
    with pytest.raises(ValidationError):
        gridfill(masked, gridtype="regular", lat=lat, method="spectral")

    # Reduced Gaussian MUST reject poisson with ValidationError
    pl = np.array([16, 20, 24, 24, 20, 16], dtype=np.int32)
    rg_data = np.zeros(int(pl.sum()), dtype=np.float64)
    rg_data[:4] = np.nan
    with pytest.raises(ValidationError):
        gridfill(rg_data, pl=pl, method="poisson")

    # Invalid method / mismatched mask shape
    with pytest.raises(ValidationError):
        gridfill(masked, method="nonexistent_method")
    with pytest.raises(ValidationError):
        gridfill(masked, mask=np.zeros((nlat + 1, nlon), dtype=bool))


def test_gridfill_preserves_dtype_layout_s2n_and_inplace():
    nlat, nlon = 25, 48
    truth, _ = _smooth_field(nlat, nlon)
    mask, _ = _realistic_wind_masks(nlat, nlon)

    for dtype in (np.float32, np.float64):
        # Legacy layout: (nlat, nlon, nt)
        arr_leg = np.stack([truth, truth * 1.1], axis=-1).astype(dtype)
        arr_leg[mask, :] = np.nan
        out_leg = gridfill(arr_leg, layout="legacy", method="harmonic")
        assert out_leg.shape == arr_leg.shape
        assert out_leg.dtype == dtype
        assert np.all(np.isfinite(out_leg))

        # C-order S2N with inplace=True
        arr_c_s2n = np.stack([truth[::-1, :], (truth * 1.1)[::-1, :]], axis=0).astype(dtype)
        arr_c_s2n[:, mask[::-1, :]] = np.nan
        out_s2n = gridfill(
            arr_c_s2n, layout="c", lat_order="S2N", method="harmonic", inplace=True
        )
        assert out_s2n is arr_c_s2n
        assert out_s2n.dtype == dtype
        assert np.all(np.isfinite(out_s2n))

        # Verify N2S vs S2N invariance
        arr_c_n2s = np.stack([truth, truth * 1.1], axis=0).astype(dtype)
        arr_c_n2s[:, mask] = np.nan
        out_n2s = gridfill(arr_c_n2s, layout="c", lat_order="N2S", method="harmonic")
        tol = 1e-3 if dtype == np.float32 else 1e-6
        assert np.allclose(out_n2s, out_s2n[:, ::-1, :], atol=tol)


@pytest.mark.parametrize("scale", [1e-5, 1e-3, 1e5])
def test_gridfill_scale_invariance_and_edge_cases(scale):
    nlat, nlon = 25, 48
    truth, _ = _smooth_field(nlat, nlon, scale=scale, offset=0.1 * scale)
    mask = np.zeros((nlat, nlon), dtype=bool)
    mask[5:12, 10:20] = True
    masked = truth.copy()
    masked[mask] = np.nan

    filled, info = gridfill(masked, method="harmonic", tol="auto", max_iter="auto", return_info=True)
    assert info.converged is True
    assert np.all(np.isfinite(filled))
    rel_rmse = float(np.sqrt(np.mean((filled[mask] - truth[mask]) ** 2))) / scale
    assert rel_rmse < 0.35

    # Zero missing fast path
    clean, info0 = gridfill(truth, return_info=True)
    assert info0.n_missing == 0 and info0.n_iter == 0
    assert np.allclose(clean, truth)

    # Constant field preservation
    const = np.full((nlat, nlon), 3.25 * scale, dtype=np.float64)
    const[mask] = np.nan
    c_filled = gridfill(const, method="harmonic")
    assert np.allclose(c_filled, 3.25 * scale, rtol=1e-5, atol=1e-12 * scale)

    # All-masked field does not crash or leave NaNs if initial_value provided
    all_masked = np.full((nlat, nlon), np.nan, dtype=np.float64)
    am_filled = gridfill(all_masked, initial_value=42.0)
    assert np.all(np.isfinite(am_filled))

    # Non-contiguous F-order input
    f_arr = np.asfortranarray(masked.copy())
    f_out = gridfill(f_arr, method="harmonic")
    assert np.allclose(f_out, filled, atol=1e-10)


def test_gridfill_delegates_to_skyborn_backend_and_init_modes():
    import skybornbackend
    from skybornspharm import _spharm_rs

    assert not hasattr(_spharm_rs, "gridfill")
    assert hasattr(skybornbackend.gridfill._gridfill, "spherical_poisson_fill")
    assert hasattr(skybornbackend.gridfill._gridfill, "SphericalPlan")

    nlat, nlon = 25, 48
    truth, _ = _smooth_field(nlat, nlon, scale=8.0, offset=270.0)
    mask, _ = _realistic_wind_masks(nlat, nlon)
    masked = np.stack([truth, truth * 1.05], axis=0)
    masked[:, mask] = np.nan

    for init_mode in ("global_mean", "zero", "constant", "value", "zonal_linear"):
        out_h, info_h = gridfill(
            masked,
            method="harmonic",
            init=init_mode,
            initial_value=275.0,
            return_info=True,
        )
        assert np.all(np.isfinite(out_h))
        assert np.allclose(out_h[:, ~mask], masked[:, ~mask])
        assert info_h.n_missing == 2 * int(mask.sum())

        out_p, info_p = gridfill(
            masked,
            method="poisson",
            init=init_mode,
            initial_value=275.0,
            return_info=True,
        )
        assert np.all(np.isfinite(out_p))
        assert np.allclose(out_p[:, ~mask], masked[:, ~mask])
        assert info_p.method == "poisson"

    plan_reg = GridFillPlan(mask, gridtype="regular", method="harmonic", init="global_mean")
    out_pr, info_pr = plan_reg.fill(masked, return_info=True)
    assert np.all(np.isfinite(out_pr))
    assert np.allclose(out_pr[:, ~mask], masked[:, ~mask])
    assert info_pr.n_missing == 2 * int(mask.sum())

    u_reg = masked.copy()
    v_reg = masked * -0.5
    u_pr, v_pr = plan_reg.fill_uv(u_reg, v_reg)
    assert np.all(np.isfinite(u_pr)) and np.all(np.isfinite(v_pr))
    assert np.allclose(u_pr[:, ~mask], u_reg[:, ~mask])

    pl = _make_reduced_pl(24)
    rg_lats, _ = gaussian_lats_wts(24)
    rg_true = np.concatenate([np.full(int(m), lat_v) for lat_v, m in zip(rg_lats, pl)])
    rg_mask = np.zeros(int(pl.sum()), dtype=bool)
    rg_mask[:12] = True
    rg_mask[-12:] = True
    rg_masked = np.stack([rg_true, rg_true * 0.9], axis=0)
    rg_masked[:, rg_mask] = np.nan

    for init_mode in ("global_mean", "zero", "constant", "value", "zonal_linear"):
        out_rg = gridfill(
            rg_masked,
            pl=pl,
            method="harmonic",
            init=init_mode,
            initial_value=10.0,
        )
        assert np.all(np.isfinite(out_rg))
        assert np.allclose(out_rg[:, ~rg_mask], rg_masked[:, ~rg_mask])

    plan_rg = GridFillPlan(rg_mask, pl=pl, method="harmonic", init="global_mean")
    out_prg = plan_rg.fill(rg_masked)
    assert np.all(np.isfinite(out_prg))
    u_prg, v_prg = plan_rg.fill_uv(rg_masked, rg_masked * 0.5)
    assert np.all(np.isfinite(u_prg)) and np.all(np.isfinite(v_prg))


def test_lap_and_missing_policy_hooks_on_transforms():
    nlat, nlon = 25, 48
    sht = SpharmTransform(nlon, nlat, gridtype="regular")
    truth, _ = _smooth_field(nlat, nlon, scale=5.0, offset=0.0)
    spec_truth = sht.grdtospec(truth, ntrunc=10)
    # Test public lap / invlap consistency
    lap_spec = sht.lapspec(spec_truth)
    roundtrip = invlap(lap_spec, rsphere=sht.rsphere)
    # Mean mode (n=0) is zeroed by lap/invlap
    spec_nomean = spec_truth.copy()
    spec_nomean[0] = 0.0
    assert np.allclose(roundtrip, spec_nomean, rtol=1e-10, atol=1e-10)
    assert np.allclose(lap(spec_truth, rsphere=sht.rsphere), lap_spec, rtol=1e-12)

    mask, _ = _realistic_wind_masks(nlat, nlon)
    masked = truth.copy()
    masked[mask] = np.nan

    # missing_policy="error" must raise ValidationError on NaN
    sht_err = SpharmTransform(nlon, nlat, gridtype="regular", missing_policy="error")
    with pytest.raises(ValidationError):
        sht_err.grdtospec(masked)

    # missing_policy="fill" must succeed seamlessly (init-level and per-call)
    spec_filled = sht.grdtospec(masked, ntrunc=10, missing_policy="fill")
    assert np.all(np.isfinite(spec_filled))
    sht_fill = SpharmTransform(
        nlon, nlat, gridtype="regular", missing_policy="fill", gridfill_kwargs={"method": "blend"}
    )
    spec_filled2 = sht_fill.grdtospec(masked, ntrunc=10)
    assert np.all(np.isfinite(spec_filled2))

    # Regrid with missing_policy="fill"
    from skybornspharm import regrid

    sht_target = SpharmTransform(36, 19, gridtype="regular")
    regridded = regrid(sht, sht_target, masked, missing_policy="fill")
    assert regridded.shape == (19, 36) and np.all(np.isfinite(regridded))


# ---------------------------------------------------------------------------
# 2. REAL Skyborn uwnd/vwnd Datasets Under Realistic Masks Across ALL Grids
# ---------------------------------------------------------------------------


def test_real_uwnd_vwnd_regular_73x144_all_methods_and_windspharm_metrics():
    u_path = _require_path(REG_U_PATH)
    v_path = _require_path(REG_V_PATH)
    u_true = np.load(u_path)  # (1, 1, 73, 144) float32 N2S
    v_true = np.load(v_path)
    assert u_true.shape == (1, 1, 73, 144)

    nlat, nlon = 73, 144
    sht = SpharmTransform(nlon, nlat, gridtype="regular", lat_order="N2S", precision="float64")
    u_truth_2d = u_true[0, 0].astype(np.float64)
    v_truth_2d = v_true[0, 0].astype(np.float64)

    vrt_truth, div_truth = sht.getvrtdivspec(u_truth_2d, v_truth_2d)
    psi_truth, chi_truth = sht.getpsichi(u_truth_2d, v_truth_2d)
    lap_u_truth = sht.spectogrd(sht.lapspec(sht.grdtospec(u_truth_2d)))

    mask_u, mask_v = _realistic_wind_masks(nlat, nlon, n2s=True)
    union_mask = mask_u | mask_v
    polar_mask = np.zeros((nlat, nlon), dtype=bool)
    polar_mask[:5, :] = True
    polar_mask[-5:, :] = True

    u_masked = u_true.copy()
    v_masked = v_true.copy()
    u_masked[:, :, mask_u] = np.nan
    v_masked[:, :, mask_v] = np.nan

    # Scalar lap ringing check: biharmonic / blend / spectral vs harmonic
    lap_err = {}
    for smethod in ("harmonic", "biharmonic", "blend", "spectral"):
        u_s = sht.fill_missing(u_masked[0, 0], method=smethod)
        assert np.all(np.isfinite(u_s))
        lap_s = sht.spectogrd(sht.lapspec(sht.grdtospec(u_s)))
        lap_err[smethod] = float(np.sqrt(np.mean((lap_s - lap_u_truth) ** 2)))
    assert lap_err["biharmonic"] < lap_err["harmonic"]
    assert lap_err["blend"] < lap_err["harmonic"]
    assert lap_err["spectral"] < lap_err["harmonic"]

    # Vector UV methods across all 6 methods + union mask check
    polar_vec_err = {}
    gap_vec_rmse = {}
    for method in ALL_SIX_METHODS:
        uf, vf, info = sht.fill_missing_uv(
            u_masked, v_masked, method=method, return_info=True
        )
        assert uf.shape == u_true.shape and vf.shape == v_true.shape
        assert uf.dtype == np.float64 and vf.dtype == np.float64
        uf32, vf32 = gridfill_vector(
            u_masked, v_masked, gridtype="regular", lat_order="N2S", method=method
        )
        assert uf32.dtype == u_true.dtype and vf32.dtype == v_true.dtype
        assert np.all(np.isfinite(uf)) and np.all(np.isfinite(vf))
        assert np.all(np.isfinite(uf32)) and np.all(np.isfinite(vf32))
        assert int(info.n_missing) == int(union_mask.sum())

        du = uf[0, 0] - u_truth_2d
        dv = vf[0, 0] - v_truth_2d
        gap_vec_rmse[method] = float(
            np.sqrt(np.mean(du[union_mask] ** 2 + dv[union_mask] ** 2))
        )
        polar_vec_err[method] = float(
            np.sqrt(np.mean(du[polar_mask] ** 2 + dv[polar_mask] ** 2))
        )

    # 3D Cartesian & spectral vector wind must outperform component-wise poisson near poles
    for smart in ("harmonic", "biharmonic", "blend", "screened", "spectral"):
        assert polar_vec_err[smart] < polar_vec_err["poisson"]
    assert gap_vec_rmse["biharmonic"] < 15.0

    # End-to-end missing_policy="fill" into getvrtdivspec & getpsichi
    vrt_f, div_f = sht.getvrtdivspec(
        u_masked[0, 0],
        v_masked[0, 0],
        missing_policy="fill",
        gridfill_kwargs={"method": "blend"},
    )
    psi_f, chi_f = sht.getpsichi(
        u_masked[0, 0],
        v_masked[0, 0],
        missing_policy="fill",
        gridfill_kwargs={"method": "blend"},
    )
    assert np.all(np.isfinite(vrt_f)) and np.all(np.isfinite(div_f))
    assert np.all(np.isfinite(psi_f)) and np.all(np.isfinite(chi_f))
    psi_rel = float(np.sqrt(np.mean((psi_f - psi_truth) ** 2)) / np.std(psi_truth))
    vrt_rel = float(np.sqrt(np.mean(np.abs(vrt_f - vrt_truth) ** 2)) / np.sqrt(np.mean(np.abs(vrt_truth) ** 2)))
    assert psi_rel < 0.15
    assert vrt_rel < 0.50


def test_real_uwnd_vwnd_monthly_mean_12x73x144_batch_and_plan():
    u_nc = _require_path(MEAN_U_NC)
    v_nc = _require_path(MEAN_V_NC)
    u_mon, v_mon = _load_nc_pair(u_nc, v_nc)  # (12, 73, 144) N2S
    assert u_mon.shape == (12, 73, 144) and v_mon.shape == (12, 73, 144)

    sht = SpharmTransform(144, 73, gridtype="regular", lat_order="N2S")
    mask_u, mask_v = _realistic_wind_masks(73, 144, n2s=True)
    union_mask = mask_u | mask_v

    u_m = u_mon.copy()
    v_m = v_mon.copy()
    u_m[:, mask_u] = np.nan
    v_m[:, mask_v] = np.nan

    plan = sht.gridfill_plan(union_mask, method="harmonic")
    u_plan, v_plan, info_plan = plan.fill_uv(u_m, v_m, return_info=True)
    u_dir, v_dir, info_dir = sht.fill_missing_uv(u_m, v_m, method="harmonic", return_info=True)
    assert u_plan.shape == (12, 73, 144)
    assert isinstance(info_plan.n_iter, int) and info_plan.n_iter >= 1
    assert info_plan.converged is True
    assert info_plan.n_missing >= int(union_mask.sum())
    assert np.all(np.isfinite(u_plan)) and np.all(np.isfinite(v_plan))
    assert np.allclose(u_plan, u_dir, atol=1e-4)
    assert np.allclose(v_plan, v_dir, atol=1e-4)

    # End-to-end 12-month missing_policy="fill" into getpsichi vs unmasked truth
    psi_true, chi_true = sht.getpsichi(u_mon, v_mon)
    psi_fill, chi_fill = sht.getpsichi(
        u_m, v_m, missing_policy="fill", gridfill_kwargs={"method": "blend"}
    )
    assert psi_fill.shape == psi_true.shape and chi_fill.shape == chi_true.shape
    assert np.all(np.isfinite(psi_fill)) and np.all(np.isfinite(chi_fill))
    psi_rel = float(np.sqrt(np.mean((psi_fill - psi_true) ** 2)) / np.std(psi_true))
    assert psi_rel < 0.15


def test_real_uwnd_vwnd_gaussian_72x144_all_methods_and_diagnostics():
    u_path = _require_path(GAUSS_U_PATH)
    v_path = _require_path(GAUSS_V_PATH)
    u_true = np.load(u_path)  # (72, 144) float32 N2S
    v_true = np.load(v_path)
    assert u_true.shape == (72, 144)

    nlat, nlon = 72, 144
    sht = SpharmTransform(nlon, nlat, gridtype="gaussian", lat_order="N2S", precision="float64")
    u_t64 = u_true.astype(np.float64)
    v_t64 = v_true.astype(np.float64)

    vrt_t, div_t = sht.getvrtdivspec(u_t64, v_t64)
    psi_t, chi_t = sht.getpsichi(u_t64, v_t64)
    lap_u_t = sht.spectogrd(sht.lapspec(sht.grdtospec(u_t64)))

    mask_u, mask_v = _realistic_wind_masks(nlat, nlon, n2s=True)
    polar_mask = np.zeros((nlat, nlon), dtype=bool)
    polar_mask[:5, :] = True
    polar_mask[-5:, :] = True

    u_m = u_true.copy()
    v_m = v_true.copy()
    u_m[mask_u] = np.nan
    v_m[mask_v] = np.nan

    # Scalar lap Gibbs ringing comparison
    lap_err = {}
    for sm in ("harmonic", "biharmonic", "blend", "spectral"):
        uf = sht.fill_missing(u_m, method=sm)
        lap_f = sht.spectogrd(sht.lapspec(sht.grdtospec(uf)))
        lap_err[sm] = float(np.sqrt(np.mean((lap_f - lap_u_t) ** 2)))
    assert lap_err["biharmonic"] < lap_err["harmonic"]
    assert lap_err["blend"] < lap_err["harmonic"]
    assert lap_err["spectral"] < lap_err["harmonic"]

    # Vector UV across all 6 methods (sht has precision="float64"; also verify gridfill_vector preserves float32)
    polar_err = {}
    for method in ALL_SIX_METHODS:
        uf, vf = sht.fill_missing_uv(u_m, v_m, method=method)
        assert uf.dtype == np.float64 and np.all(np.isfinite(uf)) and np.all(np.isfinite(vf))
        uf32, vf32 = gridfill_vector(u_m, v_m, gridtype="gaussian", lat_order="N2S", method=method)
        assert uf32.dtype == u_true.dtype and vf32.dtype == v_true.dtype
        assert np.all(np.isfinite(uf32)) and np.all(np.isfinite(vf32))
        polar_err[method] = float(
            np.sqrt(
                np.mean(
                    (uf[polar_mask] - u_t64[polar_mask]) ** 2
                    + (vf[polar_mask] - v_t64[polar_mask]) ** 2
                )
            )
        )
    for smart in ("harmonic", "biharmonic", "blend", "screened", "spectral"):
        assert polar_err[smart] < polar_err["poisson"]

    # missing_policy="fill" into getvrtdivspec & getpsichi
    vrt_f, div_f = sht.getvrtdivspec(
        u_m, v_m, missing_policy="fill", gridfill_kwargs={"method": "spectral"}
    )
    psi_f, chi_f = sht.getpsichi(
        u_m, v_m, missing_policy="fill", gridfill_kwargs={"method": "spectral"}
    )
    assert np.all(np.isfinite(vrt_f)) and np.all(np.isfinite(div_f))
    assert float(np.sqrt(np.mean((psi_f - psi_t) ** 2)) / np.std(psi_t)) < 0.12
    assert float(np.sqrt(np.mean(np.abs(vrt_f - vrt_t) ** 2)) / np.sqrt(np.mean(np.abs(vrt_t) ** 2))) < 0.45


def test_real_uwnd_vwnd_reduced_gaussian_pl_projection_and_fill():
    u_path = _require_path(GAUSS_U_PATH)
    v_path = _require_path(GAUSS_V_PATH)
    u_gauss = np.load(u_path).astype(np.float64)
    v_gauss = np.load(v_path).astype(np.float64)

    full_sht = SpharmTransform(144, 72, gridtype="gaussian", lat_order="N2S")
    pl = _make_reduced_pl(72)
    rg_sht = ReducedGaussianTransform(pl, lat_order="N2S")

    # Project real Gaussian wind field cleanly onto reduced Gaussian pl[j] via vector SHT
    vrt_g, div_g = full_sht.getvrtdivspec(u_gauss, v_gauss, ntrunc=47)
    u_rg_true, v_rg_true = rg_sht.getuv(vrt_g, div_g)
    psi_rg_true, chi_rg_true = rg_sht.getpsichi(u_rg_true, v_rg_true)

    mask_u, mask_v, lat_flat, _ = _reduced_mask_from_lat_lon(pl)
    union_mask = mask_u | mask_v
    polar_mask = np.abs(lat_flat) >= 77.5

    u_rg_masked = u_rg_true.copy()
    v_rg_masked = v_rg_true.copy()
    u_rg_masked[mask_u] = np.nan
    v_rg_masked[mask_v] = np.nan

    # Scalar & Vector across all 5 reduced-compatible methods
    for method in REDUCED_FIVE_METHODS:
        us, info_s = rg_sht.fill_missing(u_rg_masked, method=method, return_info=True)
        assert us.shape == u_rg_true.shape and np.all(np.isfinite(us))
        assert info_s.n_missing == int(mask_u.sum())

        uv_f, vv_f, info_v = rg_sht.fill_missing_uv(
            u_rg_masked, v_rg_masked, method=method, return_info=True
        )
        assert uv_f.shape == u_rg_true.shape and vv_f.shape == v_rg_true.shape
        assert np.all(np.isfinite(uv_f)) and np.all(np.isfinite(vv_f))
        assert info_v.n_missing == int(union_mask.sum())
        polar_err = float(
            np.sqrt(
                np.mean(
                    (uv_f[polar_mask] - u_rg_true[polar_mask]) ** 2
                    + (vv_f[polar_mask] - v_rg_true[polar_mask]) ** 2
                )
            )
        )
        assert polar_err < 12.0

    # Plan reuse on 2-slice batch
    rg_plan = rg_sht.gridfill_plan(union_mask, method="harmonic")
    u_b = np.stack([u_rg_masked, u_rg_masked * 1.1], axis=0)
    v_b = np.stack([v_rg_masked, v_rg_masked * 1.1], axis=0)
    ub_f, vb_f = rg_plan.fill_uv(u_b, v_b)
    assert ub_f.shape == u_b.shape and np.all(np.isfinite(ub_f)) and np.all(np.isfinite(vb_f))

    # End-to-end missing_policy="fill" into getvrtdivspec & getpsichi on reduced Gaussian
    vrt_rg_f, div_rg_f = rg_sht.getvrtdivspec(
        u_rg_masked,
        v_rg_masked,
        ntrunc=47,
        missing_policy="fill",
        gridfill_kwargs={"method": "spectral"},
    )
    psi_rg_f, chi_rg_f = rg_sht.getpsichi(
        u_rg_masked,
        v_rg_masked,
        missing_policy="fill",
        gridfill_kwargs={"method": "spectral"},
    )
    assert np.all(np.isfinite(vrt_rg_f)) and np.all(np.isfinite(div_rg_f))
    assert np.all(np.isfinite(psi_rg_f)) and np.all(np.isfinite(chi_rg_f))
    psi_rel = float(np.sqrt(np.mean((psi_rg_f - psi_rg_true) ** 2)) / np.std(psi_rg_true))
    assert psi_rel < 0.12
