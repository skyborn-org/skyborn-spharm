"""Tests for method='auto', default missing_policy='error', and edge-case coverage."""

from __future__ import annotations

import builtins
import importlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import skybornspharm as ss
from skybornspharm import (
    GridFillPlan,
    ReducedGaussianSpharmt,
    ReducedGaussianTransform,
    Spharmt,
    SpharmTransform,
    SpherepackError,
    ValidationError,
    gaussian_lats_wts,
    gridfill,
    gridfill_vector,
    regrid,
)

gf_mod = importlib.import_module("skybornspharm.gridfill")
rg_mod = importlib.import_module("skybornspharm.reduced_gaussian")
sh_mod = importlib.import_module("skybornspharm.spherical_harmonics")


def _make_smooth_scalar(nlat: int = 12, nlon: int = 24) -> np.ndarray:
    lat = np.linspace(-np.pi / 2.0, np.pi / 2.0, nlat)[:, None]
    lon = np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False)[None, :]
    return (np.cos(lat) * np.cos(lon) + 0.5 * np.sin(2.0 * lat)).astype(np.float64)


def _make_smooth_wind(nlat: int = 12, nlon: int = 24) -> tuple[np.ndarray, np.ndarray]:
    lat = np.linspace(-np.pi / 2.0, np.pi / 2.0, nlat)[:, None]
    lon = np.linspace(0.0, 2.0 * np.pi, nlon, endpoint=False)[None, :]
    u = (-np.cos(lat) * np.sin(lon) + 2.0 * np.cos(lat)).astype(np.float64)
    v = (0.5 * np.sin(2.0 * lat) * np.cos(lon)).astype(np.float64)
    return u, v


def _make_reduced_grid_spec(nlat: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pl = np.full(nlat, 16, dtype=np.int32)
    pl[0] = 8
    pl[-1] = 8
    lats, _ = gaussian_lats_wts(nlat)
    lats_s2n = np.ascontiguousarray(lats[::-1], dtype=np.float64)
    vals = []
    for j, row_len in enumerate(pl):
        phi = np.deg2rad(lats_s2n[j])
        lam = np.linspace(0.0, 2.0 * np.pi, int(row_len), endpoint=False)
        vals.append(np.cos(phi) * np.cos(lam) + 0.3 * np.sin(phi))
    return pl, lats_s2n, np.concatenate(vals).astype(np.float64)


class TestAutoSelectionAndMissingPolicy:
    """Verify method='auto' selection rules and default missing_policy='error'."""

    def test_auto_scalar_cutoff_standalone_vs_transform(self):
        base = _make_smooth_scalar(16, 32)

        # radius 1 -> harmonic for both
        f1 = base.copy()
        f1[7, 10] = np.nan
        out1, info1 = gridfill(f1, method="auto", gridtype="regular", return_info=True)
        assert info1.method == "harmonic"
        assert info1.gap_radius == 1
        assert np.isfinite(out1).all()

        # radius 2 (3x3 block has min Chebyshev/L1 distance <=2 from valid boundary)
        f2 = base.copy()
        f2[6:9, 9:12] = np.nan
        out2, info2 = gridfill(f2, method="auto", gridtype="regular", return_info=True)
        assert info2.gap_radius == 2
        assert info2.method == "harmonic"
        assert np.isfinite(out2).all()

        # radius >= 3 (6x6 block -> radius 3) -> blend in standalone
        f3 = base.copy()
        f3[5:11, 8:14] = np.nan
        out3, info3 = gridfill(f3, method="auto", gridtype="regular", return_info=True)
        assert info3.gap_radius >= 3
        assert info3.method == "blend"
        assert np.isfinite(out3).all()

        # Inside Spharmt (_for_transform=True), radius == 2 promotes to blend!
        tx = Spharmt(32, 16, gridtype="regular")
        geom_reg = gf_mod._resolve_grid_geometry(
            gridtype="regular", nlat=16, nlon=32, lat=None, pl=None, lat_order="auto"
        )
        assert (
            gf_mod._resolve_auto_method(
                np.isnan(f2),
                np.isnan(f2),
                geom_reg,
                for_transform=True,
            )
            == "blend"
        )

        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx.grdtospec(f2)

        tx_fill = SpharmTransform(32, 16, gridtype="regular", missing_policy="fill")
        assert tx_fill.missing_policy == "fill"
        spec_filled = tx_fill.grdtospec(f2)
        assert np.isfinite(spec_filled).all()

    def test_auto_vector_and_gridfill_plan(self):
        u, v = _make_smooth_wind(16, 32)
        u[6:12, 8:14] = np.nan
        v[6:12, 8:14] = np.nan
        uf, vf, info = gridfill_vector(u, v, method="auto", gridtype="regular", return_info=True)
        assert info.method == "blend"
        assert np.isfinite(uf).all() and np.isfinite(vf).all()

        mask = np.isnan(u)
        plan = GridFillPlan(mask, method="auto", gridtype="regular")
        assert plan.requested_method == "auto"
        assert plan.method == "blend"
        filled, pinfo = plan.fill(u, return_info=True)
        assert pinfo.method == "blend"
        assert np.isfinite(filled).all()

        # Small mask plan -> harmonic
        small_mask = np.zeros_like(mask)
        small_mask[4, 4] = True
        plan_small = GridFillPlan(small_mask, method="auto", gridtype="regular")
        assert plan_small.requested_method == "auto"
        assert plan_small.method == "harmonic"

        # Clean mask + auto -> harmonic
        clean_mask = np.zeros_like(mask)
        plan_clean = GridFillPlan(clean_mask, method="auto", gridtype="regular")
        assert plan_clean.method == "harmonic"

        # Empty nt == 0 batch with method="auto"
        empty = np.empty((0, 16, 32), dtype=np.float64)
        e_out, e_info = gridfill(empty, method="auto", gridtype="regular", return_info=True)
        assert e_out.shape == (0, 16, 32)
        assert e_info.method == "harmonic"

    def test_estimate_reduced_gap_radius_branches(self):
        pl = np.array([8, 12, 12, 12, 12, 8], dtype=np.int32)
        total = int(pl.sum())

        # Empty mask
        assert gf_mod._estimate_reduced_gap_radius(np.zeros(total, dtype=bool), pl) == 0
        # Full mask
        assert gf_mod._estimate_reduced_gap_radius(np.ones(total, dtype=bool), pl) == len(pl)

        # Single row completely masked + cyclic wrap on another row
        m = np.zeros(total, dtype=bool)
        offset = int(pl[0])
        m[offset : offset + pl[1]] = True  # entire row 1 masked -> np.all(row)
        # Wrap around in row 2
        off2 = offset + int(pl[1])
        m[off2] = True
        m[off2 + int(pl[2]) - 1] = True
        rad_large = gf_mod._estimate_reduced_gap_radius(m, pl)
        assert rad_large >= 1

        # 3-row x 3-col patch -> cutoff 2
        pl2 = np.array([12, 16, 16, 16, 16, 12], dtype=np.int32)
        m2 = np.zeros(int(pl2.sum()), dtype=bool)
        pos = int(pl2[0])
        for r in range(1, 4):
            m2[pos + 2 : pos + 5] = True
            pos += int(pl2[r])
        assert gf_mod._estimate_reduced_gap_radius(m2, pl2) == 2

        # 5-row x 5-col patch -> radius >= 3
        pl3 = np.full(8, 16, dtype=np.int32)
        m3 = np.zeros(int(pl3.sum()), dtype=bool)
        for r in range(1, 6):
            m3[r * 16 + 2 : r * 16 + 7] = True
        assert gf_mod._estimate_reduced_gap_radius(m3, pl3) >= 3

        # Per-slice differing mask in _resolve_auto_method
        geom = gf_mod._resolve_grid_geometry(
            gridtype="reduced_gaussian", nlat=len(pl3), nlon=None, lat=None, pl=pl3, lat_order="auto"
        )
        batch_mask = np.zeros((2, int(pl3.sum())), dtype=bool)
        batch_mask[1] = m3
        assert gf_mod._resolve_auto_method(batch_mask, None, geom) == "blend"

        # No missing anywhere in batch with mask_c only
        zero_batch = np.zeros((2, int(pl3.sum())), dtype=bool)
        assert gf_mod._resolve_auto_method(zero_batch, None, geom) == "harmonic"

    def test_missing_policy_default_error_and_fill_all_methods(self):
        f = _make_smooth_scalar(10, 20)
        u, v = _make_smooth_wind(10, 20)
        f_nan = f.copy()
        f_nan[4, 5] = np.nan
        f_ma = np.ma.masked_where(np.isnan(f_nan), f)
        u_nan, v_nan = u.copy(), v.copy()
        u_nan[4, 5] = np.nan

        tx_err = Spharmt(20, 10, gridtype="regular")
        assert tx_err.missing_policy == "error"

        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx_err.grdtospec(f_nan)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx_err.grdtospec(f_ma)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx_err.getvrtdivspec(u_nan, v_nan)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx_err.getvrtspec(u_nan, v_nan)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx_err.getdivspec(u_nan, v_nan)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx_err.getpsichi(u_nan, v_nan)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx_err.getpsi(u_nan, v_nan)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx_err.getchi(u_nan, v_nan)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx_err.getpsichispec(u_nan, v_nan)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx_err.getpsispec(u_nan, v_nan)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            tx_err.getchispec(u_nan, v_nan)

        tx_fill = SpharmTransform(20, 10, gridtype="regular", missing_policy="fill")
        assert np.isfinite(tx_fill.grdtospec(f)).all()  # clean fast path in fill mode
        assert np.isfinite(tx_fill.grdtospec(f_nan)).all()
        assert np.isfinite(tx_fill.grdtospec(f_ma)).all()
        vrt, div = tx_fill.getvrtdivspec(u_nan, v_nan)
        assert np.isfinite(vrt).all() and np.isfinite(div).all()
        assert np.isfinite(tx_fill.getvrtspec(u_nan, v_nan)).all()
        assert np.isfinite(tx_fill.getdivspec(u_nan, v_nan)).all()
        psi, chi = tx_fill.getpsichi(u_nan, v_nan)
        assert np.isfinite(psi).all() and np.isfinite(chi).all()
        assert np.isfinite(tx_fill.getpsi(u_nan, v_nan)).all()
        assert np.isfinite(tx_fill.getchi(u_nan, v_nan)).all()
        psis, chis = tx_fill.getpsichispec(u_nan, v_nan)
        assert np.isfinite(psis).all() and np.isfinite(chis).all()
        assert np.isfinite(tx_fill.getpsispec(u_nan, v_nan)).all()
        assert np.isfinite(tx_fill.getchispec(u_nan, v_nan)).all()

        # Explicitly overriding method inside gridfill_kwargs uses explicit method branch
        tx_poisson = Spharmt(
            20,
            10,
            gridtype="regular",
            missing_policy="fill",
            gridfill_kwargs={"method": "poisson"},
        )
        assert np.isfinite(tx_poisson.grdtospec(f_nan)).all()
        assert np.isfinite(tx_poisson.getvrtspec(u_nan, v_nan)).all()

        # Regrid missing_policy forwarding
        tx_dst = Spharmt(16, 8, gridtype="regular")
        with pytest.raises(ValidationError, match="masked or non-finite"):
            regrid(tx_err, tx_dst, f_nan)
        out_reg = regrid(tx_fill, tx_dst, f_nan)
        assert out_reg.shape == (8, 16) and np.isfinite(out_reg).all()

        # Reduced Gaussian default missing_policy="error" and "fill"
        pl, lats, rg_f = _make_reduced_grid_spec(8)
        rg_err = ReducedGaussianSpharmt(pl, lat=lats)
        assert rg_err.missing_policy == "error"
        rg_nan = rg_f.copy()
        rg_nan[12] = np.nan
        with pytest.raises(ValidationError, match="masked or non-finite"):
            rg_err.grdtospec(rg_nan)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            rg_err.getvrtdivspec(rg_nan, rg_f)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            rg_err.getvrtspec(rg_nan, rg_f)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            rg_err.getdivspec(rg_nan, rg_f)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            rg_err.getpsichi(rg_nan, rg_f)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            rg_err.getpsi(rg_nan, rg_f)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            rg_err.getchi(rg_nan, rg_f)
        with pytest.raises(ValidationError, match="masked or non-finite"):
            rg_err.getpsichispec(rg_nan, rg_f)

        rg_fill = ReducedGaussianTransform(
            pl, lat=lats, missing_policy="fill", gridfill_kwargs={"method": "auto"}
        )
        assert np.isfinite(rg_fill.grdtospec(rg_nan)).all()
        assert np.isfinite(rg_fill.fill_missing(rg_nan)).all()
        ru, rv = rg_fill.fill_missing_uv(rg_nan, rg_f)
        assert np.isfinite(ru).all() and np.isfinite(rv).all()
        rg_plan = rg_fill.gridfill_plan(np.isnan(rg_nan), method="auto")
        assert isinstance(rg_plan, GridFillPlan)


class TestGridfillEdgeCasesAndCoverage:
    """Target every uncovered helper and edge branch in skybornspharm.gridfill."""

    def test_backend_loader_errors(self, monkeypatch):
        real_import = builtins.__import__

        def fail_import(name, *args, **kwargs):
            if name == "skybornbackend.gridfill" or name.startswith("skybornbackend.gridfill"):
                raise ImportError("simulated missing")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fail_import)
        with pytest.raises(SpherepackError, match="skyborn-backend>=0.2.0 is required"):
            gf_mod._gridfill_backend()
        monkeypatch.undo()

        # Missing attributes on module -> upgrade SpherepackError
        fake_pkg = SimpleNamespace(_gridfill=SimpleNamespace())
        monkeypatch.setitem(sys.modules, "skybornbackend.gridfill", fake_pkg)
        with pytest.raises(SpherepackError, match="upgrade skyborn-backend"):
            gf_mod._gridfill_backend()

    def test_validators_and_small_helpers(self):
        assert gf_mod._map_backend_init_mode("global_mean") == "zonal_mean"
        assert gf_mod._slice_global_valid_mean(np.array([1.0]), np.array([True])) == 0.0
        assert gf_mod._slice_global_valid_mean(np.array([np.nan, np.inf]), np.array([False, False])) == 0.0

        with pytest.raises(ValidationError, match="method must be a string"):
            gf_mod._validate_method(123)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="method must be one of"):
            gf_mod._validate_method("unknown")

        with pytest.raises(ValidationError, match="init must be a string"):
            gf_mod._validate_init_mode(123, 0.0)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="init must be one of"):
            gf_mod._validate_init_mode("bad", 0.0)
        with pytest.raises(ValidationError, match="finite float"):
            gf_mod._validate_init_mode("value", "abc")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="must be finite"):
            gf_mod._validate_init_mode("value", np.nan)
        assert gf_mod._validate_init_mode("constant", 3.5) == ("value", 3.5)
        assert gf_mod._validate_init_mode("zero", 9.0) == ("value", 0.0)

        with pytest.raises(ValidationError, match="vector_mode must be a string"):
            gf_mod._validate_vector_mode(1)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="vector_mode must be one of"):
            gf_mod._validate_vector_mode("bad")

        with pytest.raises(ValidationError, match="positive number"):
            gf_mod._validate_rsphere("bad")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="must be positive"):
            gf_mod._validate_rsphere(-1.0)

        assert gf_mod._validate_tol("auto", "poisson") == 1e-4
        assert gf_mod._validate_tol("auto", "spectral") == 1e-6
        assert gf_mod._validate_tol("auto", "harmonic") == 1e-5
        with pytest.raises(ValidationError, match='tol must be "auto"'):
            gf_mod._validate_tol("bad", "harmonic")
        with pytest.raises(ValidationError, match='tol must be "auto"'):
            gf_mod._validate_tol(True, "harmonic")
        with pytest.raises(ValidationError, match='tol must be "auto"'):
            gf_mod._validate_tol(object(), "harmonic")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="positive and finite"):
            gf_mod._validate_tol(0.0, "harmonic")

        assert gf_mod._validate_max_iter("auto", "poisson") == 500
        assert gf_mod._validate_max_iter("auto", "harmonic") is None
        with pytest.raises(ValidationError, match='max_iter must be "auto"'):
            gf_mod._validate_max_iter("nope", "harmonic")
        with pytest.raises(ValidationError, match='max_iter must be "auto"'):
            gf_mod._validate_max_iter(True, "harmonic")
        with pytest.raises(ValidationError, match="max_iter must be >= 1"):
            gf_mod._validate_max_iter(0, "harmonic")

        assert gf_mod._validate_relax(None, "poisson") == 0.6
        assert gf_mod._validate_relax(None, "harmonic") is None
        with pytest.raises(ValidationError, match="float in"):
            gf_mod._validate_relax(False, "poisson")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="float in"):
            gf_mod._validate_relax("bad", "poisson")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="strictly in"):
            gf_mod._validate_relax(2.5, "poisson")

        with pytest.raises(ValidationError, match="length_scale"):
            gf_mod._validate_pde_params("screened", 1.0, True, 0.5, 1.0, 1e-6)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="length_scale must be positive"):
            gf_mod._validate_pde_params("screened", 1.0, 0.0, 0.5, 1.0, 1e-6)
        with pytest.raises(ValidationError, match="blend_alpha"):
            gf_mod._validate_pde_params("blend", 1.0, None, 1.5, 1.0, 1e-6)
        with pytest.raises(ValidationError, match="blend_length"):
            gf_mod._validate_pde_params("blend", 1.0, None, 0.5, 0.0, 1e-6)
        with pytest.raises(ValidationError, match="spectral_reg"):
            gf_mod._validate_pde_params("spectral", 1.0, None, 0.5, 1.0, -1e-6)

        with pytest.raises(ValidationError, match="pl must be rank 1"):
            gf_mod._validate_pl(np.ones((2, 2), dtype=np.int32))
        with pytest.raises(ValidationError, match="at least"):
            gf_mod._validate_pl(np.array([8, 8], dtype=np.int32))
        with pytest.raises(ValidationError, match="integer dtype"):
            gf_mod._validate_pl(np.array([8.0, 8.0, 8.0, 8.0]))
        with pytest.raises(ValidationError, match="each reduced Gaussian row"):
            gf_mod._validate_pl(np.array([2, 8, 8, 8], dtype=np.int32))

    def test_geometry_layout_and_mask_helpers(self):
        with pytest.raises(ValidationError, match="gridtype must be"):
            gf_mod._resolve_grid_geometry(gridtype=123, nlat=8, nlon=16, lat=None, pl=None, lat_order="auto")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="gridtype must be"):
            gf_mod._resolve_grid_geometry(
                gridtype="curvilinear", nlat=8, nlon=16, lat=None, pl=None, lat_order="auto"
            )
        with pytest.raises(ValidationError, match="pl must be provided"):
            gf_mod._resolve_grid_geometry(
                gridtype="reduced_gaussian", nlat=8, nlon=16, lat=None, pl=None, lat_order="auto"
            )
        pl_ok = np.array([8, 12, 12, 8], dtype=np.int32)
        with pytest.raises(ValidationError, match="does not match nlat"):
            gf_mod._resolve_grid_geometry(
                gridtype="reduced_gaussian", nlat=6, nlon=None, lat=None, pl=pl_ok, lat_order="auto"
            )
        with pytest.raises(ValidationError, match="when pl is provided"):
            gf_mod._resolve_grid_geometry(
                gridtype="curvilinear", nlat=4, nlon=None, lat=None, pl=pl_ok, lat_order="auto"
            )
        with pytest.raises(ValidationError, match="nlat must be >="):
            gf_mod._resolve_grid_geometry(
                gridtype="regular", nlat=2, nlon=16, lat=None, pl=None, lat_order="auto"
            )
        with pytest.raises(ValidationError, match="nlon must be >="):
            gf_mod._resolve_grid_geometry(
                gridtype="regular", nlat=8, nlon=2, lat=None, pl=None, lat_order="auto"
            )

        lat_s2n = np.linspace(-80.0, 80.0, 6)
        with pytest.raises(ValidationError, match="rank 1"):
            gf_mod._resolve_grid_geometry(
                gridtype="regular", nlat=6, nlon=12, lat=np.zeros((6, 1)), pl=None, lat_order="auto"
            )
        with pytest.raises(ValidationError, match="finite"):
            gf_mod._resolve_grid_geometry(
                gridtype="regular",
                nlat=6,
                nlon=12,
                lat=np.array([np.nan, 1, 2, 3, 4, 5]),
                pl=None,
                lat_order="auto",
            )
        with pytest.raises(ValidationError, match="monotonic"):
            gf_mod._resolve_grid_geometry(
                gridtype="regular",
                nlat=6,
                nlon=12,
                lat=np.array([0, 2, 1, 3, 4, 5.0]),
                pl=None,
                lat_order="auto",
            )
        with pytest.raises(ValidationError, match="north_to_south"):
            gf_mod._resolve_grid_geometry(
                gridtype="regular", nlat=6, nlon=12, lat=lat_s2n, pl=None, lat_order="north_to_south"
            )
        with pytest.raises(ValidationError, match="south_to_north"):
            gf_mod._resolve_grid_geometry(
                gridtype="regular", nlat=6, nlon=12, lat=lat_s2n[::-1], pl=None, lat_order="south_to_north"
            )
        with pytest.raises(ValidationError, match="within \\[-90, 90\\]"):
            gf_mod._resolve_grid_geometry(
                gridtype="reduced_gaussian",
                nlat=4,
                nlon=None,
                lat=np.array([-100.0, -30.0, 30.0, 100.0]),
                pl=pl_ok,
                lat_order="auto",
            )

        g_custom = gf_mod._resolve_grid_geometry(
            gridtype="regular", nlat=6, nlon=12, lat=lat_s2n, pl=None, lat_order="auto"
        )
        assert g_custom.south_to_north is True
        g_n2s = gf_mod._resolve_grid_geometry(
            gridtype="regular", nlat=6, nlon=12, lat=None, pl=None, lat_order="north_to_south"
        )
        assert g_n2s.south_to_north is False

        # _compute_gap_radius_fallback
        assert gf_mod._compute_gap_radius_fallback(np.zeros((6, 12), dtype=bool), False) == 0
        assert gf_mod._compute_gap_radius_fallback(np.ones((6, 12), dtype=bool), False) == 12
        assert gf_mod._compute_gap_radius_fallback(np.array([True, False]), True) == 1
        m_bfs = np.zeros((8, 12), dtype=bool)
        m_bfs[2:6, 3:7] = True
        assert gf_mod._compute_gap_radius_fallback(m_bfs, False) == 2

        # _aggregate_infos empty
        empty_info = gf_mod._aggregate_infos([], "harmonic")
        assert empty_info.n_iter == 0 and empty_info.method == "harmonic"

        # Method/geometry constraints
        g_reg = gf_mod._resolve_grid_geometry(
            gridtype="regular", nlat=8, nlon=16, lat=None, pl=None, lat_order="auto"
        )
        g_red = gf_mod._resolve_grid_geometry(
            gridtype="reduced_gaussian", nlat=4, nlon=None, lat=None, pl=pl_ok, lat_order="auto"
        )
        with pytest.raises(ValidationError, match="poisson"):
            gf_mod._validate_method_geometry("poisson", "component", g_red, None)
        with pytest.raises(ValidationError, match="standard Gaussian"):
            g_red_badlat = gf_mod._resolve_grid_geometry(
                gridtype="reduced_gaussian",
                nlat=4,
                nlon=None,
                lat=np.linspace(-60.0, 60.0, 4),
                pl=pl_ok,
                lat_order="auto",
            )
            gf_mod._validate_method_geometry("spectral", "auto", g_red_badlat, None)
        with pytest.raises(ValidationError, match="pole-inclusive"):
            g_nonuni = gf_mod._resolve_grid_geometry(
                gridtype="regular",
                nlat=6,
                nlon=12,
                lat=np.linspace(-75.0, 75.0, 6),
                pl=None,
                lat_order="auto",
            )
            gf_mod._validate_method_geometry("spectral", "auto", g_nonuni, None)
        with pytest.raises(ValidationError, match="standard Gaussian"):
            g_ngauss = gf_mod._resolve_grid_geometry(
                gridtype="gaussian",
                nlat=6,
                nlon=12,
                lat=np.linspace(-75.0, 75.0, 6),
                pl=None,
                lat_order="auto",
            )
            gf_mod._validate_method_geometry("spectral", "auto", g_ngauss, None)
        with pytest.raises(ValidationError, match="within \\[-90, 90\\]"):
            gf_mod._resolve_grid_geometry(
                gridtype="regular",
                nlat=4,
                nlon=8,
                lat=np.array([-95.0, -30.0, 30.0, 95.0]),
                pl=None,
                lat_order="auto",
            )
        with pytest.raises(ValidationError, match="within \\[-90, 90\\]"):
            gf_mod._resolve_grid_geometry(
                gridtype="gaussian",
                nlat=4,
                nlon=8,
                lat=np.array([-95.0, -30.0, 30.0, 95.0]),
                pl=None,
                lat_order="auto",
            )
        with pytest.raises(ValidationError, match="ntrunc"):
            gf_mod._validate_method_geometry("spectral", "auto", g_reg, ntrunc=True)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="ntrunc must be"):
            gf_mod._validate_method_geometry("spectral", "auto", g_reg, ntrunc=99)

        # Layout & extraction errors
        with pytest.raises(ValidationError, match="at least a rank 2"):
            gf_mod._infer_2d_layout_and_shape(np.zeros(4), "auto", None, None, (4, 8), "op")
        with pytest.raises(ValidationError, match="trailing grid shape"):
            gf_mod._infer_2d_layout_and_shape(np.zeros((8, 4, 2)), "c", None, None, (4, 8), "op")
        with pytest.raises(ValidationError, match="leading grid shape"):
            gf_mod._infer_2d_layout_and_shape(np.zeros((2, 4, 8)), "legacy", None, None, (4, 8), "op")
        f_sq = np.asfortranarray(np.zeros((6, 6, 6)))
        assert gf_mod._infer_2d_layout_and_shape(f_sq, "auto", None, None, (6, 6), "op") == (
            "legacy",
            6,
            6,
            (6,),
        )
        assert gf_mod._infer_2d_layout_and_shape(np.zeros((6, 6, 6)), "auto", None, None, (6, 6), "op") == (
            "c",
            6,
            6,
            (6,),
        )
        # expected_spatial=None branches
        assert gf_mod._infer_2d_layout_and_shape(np.zeros((2, 6, 12)), "c", None, None, None, "op") == (
            "c",
            6,
            12,
            (2,),
        )
        assert gf_mod._infer_2d_layout_and_shape(np.zeros((6, 12, 2)), "legacy", None, None, None, "op") == (
            "legacy",
            6,
            12,
            (2,),
        )
        assert (
            gf_mod._infer_2d_layout_and_shape(
                np.zeros((2, 6, 12)), "auto", None, np.zeros((6, 12), dtype=bool), None, "op"
            )[0]
            == "c"
        )
        assert (
            gf_mod._infer_2d_layout_and_shape(
                np.zeros((6, 12, 2)), "auto", None, np.zeros((6, 12), dtype=bool), None, "op"
            )[0]
            == "legacy"
        )
        assert (
            gf_mod._infer_2d_layout_and_shape(
                np.zeros((2, 6, 12)), "auto", np.linspace(-80, 80, 6), None, None, "op"
            )[0]
            == "c"
        )
        assert (
            gf_mod._infer_2d_layout_and_shape(
                np.zeros((6, 12, 2)), "auto", np.linspace(-80, 80, 6), None, None, "op"
            )[0]
            == "legacy"
        )
        assert (
            gf_mod._infer_2d_layout_and_shape(
                np.asfortranarray(np.zeros((6, 12, 2))), "auto", None, None, None, "op"
            )[0]
            == "legacy"
        )
        assert (
            gf_mod._infer_2d_layout_and_shape(np.zeros((2, 6, 12)), "auto", None, None, None, "op")[0] == "c"
        )
        # Single-plane wrong shape & legacy auto branches
        with pytest.raises(ValidationError, match="needs shape"):
            gf_mod._infer_2d_layout_and_shape(np.zeros((3, 5)), "auto", None, None, (4, 8), "op")
        assert (
            gf_mod._infer_2d_layout_and_shape(np.zeros((4, 8, 2)), "auto", None, None, (4, 8), "op")[0]
            == "legacy"
        )
        assert (
            gf_mod._infer_2d_layout_and_shape(np.zeros((4, 8, 2)), "legacy", None, None, (4, 8), "op")[0]
            == "legacy"
        )
        assert gf_mod._infer_2d_layout_and_shape(np.zeros((2, 4, 8)), "c", None, None, (4, 8), "op")[0] == "c"
        # Reduced layout branches (2D matching auto legacy & errors)
        with pytest.raises(ValidationError, match="needs packed size"):
            gf_mod._infer_reduced_layout_and_shape(np.zeros(5), "auto", 10, "op")
        assert gf_mod._infer_reduced_layout_and_shape(np.zeros((10, 2)), "auto", 10, "op") == ("legacy", (2,))
        assert gf_mod._infer_reduced_layout_and_shape(np.zeros((10, 2)), "legacy", 10, "op") == (
            "legacy",
            (2,),
        )
        # Bad inplace dtype & precision mismatch
        with pytest.raises(ValidationError, match="float32 or float64"):
            gf_mod._extract_raw_and_ma_mask(np.zeros((4, 8), dtype=np.int32), True, "auto", "data")
        with pytest.raises(ValidationError, match="conflicts with precision"):
            gf_mod._extract_raw_and_ma_mask(np.zeros((4, 8), dtype=np.float32), True, "double", "data")
        with pytest.raises(ValidationError, match="needs grid shape"):
            gf_mod._infer_2d_layout_and_shape(np.zeros((3, 5, 7)), "auto", None, None, (4, 8), "op")

        with pytest.raises(ValidationError, match="at least a rank 1"):
            gf_mod._infer_reduced_layout_and_shape(np.array(1.0), "auto", 40, "op")
        with pytest.raises(ValidationError, match="trailing"):
            gf_mod._infer_reduced_layout_and_shape(np.zeros((40, 2)), "c", 40, "op")
        with pytest.raises(ValidationError, match="leading"):
            gf_mod._infer_reduced_layout_and_shape(np.zeros((2, 40)), "legacy", 40, "op")
        assert gf_mod._infer_reduced_layout_and_shape(
            np.asfortranarray(np.zeros((10, 10))), "auto", 10, "op"
        ) == ("legacy", (10,))
        with pytest.raises(ValidationError, match="needs packed dimension"):
            gf_mod._infer_reduced_layout_and_shape(np.zeros((3, 5)), "auto", 10, "op")

        # inplace=True errors & writeback paths
        ro = np.zeros((6, 12))
        ro.setflags(write=False)
        with pytest.raises(ValidationError, match="writeable"):
            gf_mod._extract_raw_and_ma_mask(ro, True, "auto", "data")
        with pytest.raises(ValidationError, match="ndarray"):
            gf_mod._extract_raw_and_ma_mask([[1.0, 2.0]], True, "auto", "data")
        # Legacy F-order inplace writeback
        leg = np.zeros((6, 12, 2))
        gf_mod._write_back_inplace(leg, np.ones((2, 6, 12)), "legacy", (6, 12), (2,))
        assert np.all(leg == 1.0)
        red_leg = np.zeros((40, 2))
        gf_mod._write_back_inplace(red_leg, np.ones((2, 40)), "legacy", (40,), (2,))
        assert np.all(red_leg == 1.0)

        # Legacy non-aliased inplace writeback (hits _write_back_inplace lines 656-659)
        leg_ro = np.empty((2, 6, 12), dtype=np.float64)
        gf_mod._write_back_inplace(leg_ro, np.ones((2, 6, 12), dtype=np.float64), "c", (6, 12), (2,))
        assert np.all(leg_ro == 1.0)

        # _normalize_mask_array with invalid explicit mask, full-shape mask, ma_mask union, & nt == 0
        work = np.zeros((2, 6, 12))
        with pytest.raises(ValidationError, match="must have shape"):
            gf_mod._normalize_mask_array(
                np.zeros((3, 3), dtype=bool), None, work, "c", (6, 12), (2,), (2, 6, 12), "mask"
            )
        comb, sh_m = gf_mod._normalize_mask_array(
            np.zeros((2, 6, 12), dtype=bool),
            np.ones((6, 12), dtype=bool),
            work,
            "c",
            (6, 12),
            (2,),
            (2, 6, 12),
            "mask",
        )
        assert comb.all() and sh_m is not None
        # Mixed explicit full-shape mask (not all equal) yields shared_mask is None
        mix_full = np.zeros((2, 6, 12), dtype=bool)
        mix_full[0, 1, 2] = True
        comb_mix, sh_none = gf_mod._normalize_mask_array(
            mix_full, None, work, "c", (6, 12), (2,), (2, 6, 12), "mask"
        )
        assert comb_mix[0, 1, 2] and not comb_mix[1, 1, 2] and sh_none is None
        comb0, sh0 = gf_mod._normalize_mask_array(
            None, None, np.empty((0, 6, 12)), "c", (6, 12), (0,), (0, 6, 12), "mask"
        )
        assert comb0.shape == (0, 6, 12) and not sh0.any()

    def test_spectral_poisson_component_cartesian_and_plan_edges(self):
        base = _make_smooth_scalar(12, 24)
        u, v = _make_smooth_wind(12, 24)

        # Scalar spectral: 0-missing, all-masked, per-slice differing masks, max_iter=1, nt=0
        b_mix = np.stack([base, np.full_like(base, np.nan), base.copy()])
        b_mix[2, 5:7, 10:12] = np.nan
        out_mix, info_mix = gridfill(
            b_mix, method="spectral", gridtype="regular", max_iter=1, initial_value=2.5, return_info=True
        )
        assert np.allclose(out_mix[1], 2.5)
        assert info_mix.n_missing > 0

        out0, info0 = gridfill(np.empty((0, 12, 24)), method="spectral", gridtype="regular", return_info=True)
        assert out0.shape == (0, 12, 24) and info0.n_iter == 0

        # Vector spectral: 0-missing, all-masked, differing masks, max_iter=1, nt=0
        umix = np.stack([u, np.full_like(u, np.nan), u.copy()])
        vmix = np.stack([v, np.full_like(v, np.nan), v.copy()])
        umix[2, 4:6, 8:10] = np.nan
        vmix[2, 4:6, 8:10] = np.nan
        uo, vo, vinfo = gridfill_vector(
            umix,
            vmix,
            method="spectral",
            gridtype="regular",
            max_iter=1,
            initial_value=-1.0,
            return_info=True,
        )
        assert np.allclose(uo[1], -1.0) and np.allclose(vo[1], -1.0)
        assert vinfo.method == "spectral"

        u0, v0, vi0 = gridfill_vector(
            np.empty((0, 12, 24)),
            np.empty((0, 12, 24)),
            method="spectral",
            gridtype="regular",
            return_info=True,
        )
        assert u0.shape == (0, 12, 24) and vi0.n_iter == 0

        # Poisson with vector_mode="cartesian" and global_mean init and nt == 0
        up, vp = u.copy(), v.copy()
        up[3:5, 6:8] = np.nan
        vp[3:5, 6:8] = np.nan
        u_pc, v_pc, i_pc = gridfill_vector(
            up,
            vp,
            method="poisson",
            vector_mode="cartesian",
            init="global_mean",
            gridtype="regular",
            return_info=True,
        )
        assert i_pc.method == "poisson"
        assert np.isfinite(u_pc).all() and np.isfinite(v_pc).all()

        # Vector component mode
        u_comp, v_comp, i_comp = gridfill_vector(
            up, vp, method="harmonic", vector_mode="component", gridtype="regular", return_info=True
        )
        assert i_comp.method == "harmonic"
        assert np.isfinite(u_comp).all() and np.isfinite(v_comp).all()

        # Poisson nt == 0 scalar & vector
        p0, pi0 = gridfill(np.empty((0, 12, 24)), method="poisson", gridtype="regular", return_info=True)
        assert p0.shape == (0, 12, 24) and pi0.method == "poisson"
        up0, vp0, vpi0 = gridfill_vector(
            np.empty((0, 12, 24)),
            np.empty((0, 12, 24)),
            method="poisson",
            gridtype="regular",
            return_info=True,
        )
        assert up0.shape == (0, 12, 24) and vpi0.method == "poisson"

        # Invalid u/v shape or dtype mismatch
        with pytest.raises(ValidationError, match="same shape"):
            gridfill_vector(u, np.zeros((10, 20)), gridtype="regular")
        with pytest.raises(ValidationError, match="matching dtypes"):
            gridfill_vector(u.astype(np.float32), v.astype(np.float64), inplace=True, gridtype="regular")
        # Inplace vector writeback
        uc_in, vc_in = up.copy(), vp.copy()
        gridfill_vector(uc_in, vc_in, inplace=True, method="harmonic", gridtype="regular")
        assert np.isfinite(uc_in).all() and np.isfinite(vc_in).all()

        # GridFillPlan validation & execution edge cases
        with pytest.raises(ValidationError, match="2D"):
            GridFillPlan(np.zeros((2, 6, 12), dtype=bool), gridtype="regular")
        pl, lats, rg_f = _make_reduced_grid_spec(8)
        with pytest.raises(ValidationError, match="1D"):
            GridFillPlan(np.zeros((8, 16), dtype=bool), gridtype="reduced_gaussian", pl=pl, lat=lats)
        with pytest.raises(ValidationError, match="does not match sum"):
            GridFillPlan(np.zeros(5, dtype=bool), gridtype="reduced_gaussian", pl=pl, lat=lats)

        mask2 = np.zeros((12, 24), dtype=bool)
        mask2[5, 8] = True
        plan_pois = GridFillPlan(mask2, method="poisson", gridtype="regular")
        assert np.isfinite(plan_pois.fill(base)).all()
        pu, pv = plan_pois.fill_uv(u, v)
        assert np.isfinite(pu).all() and np.isfinite(pv).all()
        assert plan_pois.fill(np.empty((0, 12, 24)), return_info=True)[1].n_iter == 0
        # Non-finite outside mask in fill_uv raises
        u_bad = u.copy()
        u_bad[1, 1] = np.nan
        with pytest.raises(ValidationError, match="non-finite values outside"):
            plan_pois.fill_uv(u_bad, v)
        # Lazy spectral core creation on fill_uv(vector_mode="spectral") when initially harmonic
        plan_h_spec = GridFillPlan(mask2, method="harmonic", gridtype="regular")
        assert plan_h_spec._core is None
        us, vs = plan_h_spec.fill_uv(u, v, vector_mode="spectral")
        assert np.isfinite(us).all() and np.isfinite(vs).all()
        # MaskedArray mismatch raises ValidationError
        ma_diff = np.ma.masked_where(np.arange(288).reshape(12, 24) == 0, base)
        with pytest.raises(ValidationError, match="does not match GridFillPlan mask"):
            plan_pois.fill(ma_diff)
        # Non-finite outside plan mask raises ValidationError
        extra_nan = base.copy()
        extra_nan[1, 1] = np.nan
        with pytest.raises(ValidationError, match="non-finite values outside"):
            plan_pois.fill(extra_nan)
        # GridFillPlan with init="global_mean" and harmonic method
        plan_gm = GridFillPlan(mask2, method="harmonic", init="global_mean", gridtype="regular")
        assert np.isfinite(plan_gm.fill(base)).all()
        assert np.isfinite(plan_gm.fill_uv(u, v)[0]).all()
        # Spectral GridFillPlan (regular) fill & fill_uv + vector_mode override + inplace
        plan_spec = GridFillPlan(mask2, method="spectral", gridtype="regular")
        s_in = base.copy()
        s_in[mask2] = np.nan
        plan_spec.fill(s_in, inplace=True)
        assert np.isfinite(s_in).all()
        uu, vv = plan_spec.fill_uv(u, v)
        assert np.isfinite(uu).all() and np.isfinite(vv).all()

        plan_harm = GridFillPlan(mask2, method="harmonic", gridtype="regular")
        assert plan_harm.fill_uv(u, v, vector_mode="component")[0].shape == u.shape
        u_in2, v_in2 = u.copy(), v.copy()
        plan_harm.fill_uv(u_in2, v_in2, inplace=True)
        assert np.isfinite(u_in2).all()
        assert (
            plan_harm.fill_uv(np.empty((0, 12, 24)), np.empty((0, 12, 24)), return_info=True)[2].n_iter == 0
        )
        with pytest.raises(ValidationError, match="same shape"):
            plan_harm.fill_uv(u, np.zeros((8, 16)))
        with pytest.raises(ValidationError, match="matching dtypes"):
            plan_harm.fill_uv(u.astype(np.float32), v.astype(np.float64), inplace=True)

        # Reduced Gaussian GridFillPlan fill & fill_uv
        rmask = np.zeros(int(pl.sum()), dtype=bool)
        rmask[10] = True
        rplan = GridFillPlan(rmask, method="harmonic", gridtype="reduced_gaussian", pl=pl, lat=lats)
        rf_out, ri = rplan.fill(rg_f, return_info=True)
        assert rf_out.shape == rg_f.shape and ri.method == "harmonic"
        ru2, rv2, rvi = rplan.fill_uv(rg_f, rg_f, vector_mode="cartesian", return_info=True)
        assert ru2.shape == rg_f.shape and rvi.method == "harmonic"

        # Mask on full GridFillPlan matching original non-finite check
        gf_legacy = np.asfortranarray(np.stack([base, base], axis=-1))
        out_leg = gridfill(gf_legacy, mask=mask2, method="harmonic", gridtype="regular", layout="legacy")
        assert out_leg.shape == gf_legacy.shape

        # Plan error branches in gridfill & gridfill_vector
        with pytest.raises(ValidationError, match="GridFillPlan instance"):
            gridfill(base, plan="bad")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="does not match"):
            gridfill(base, mask=np.zeros_like(mask2), plan=plan_harm)
        assert np.isfinite(gridfill(base, plan=plan_harm)).all()
        with pytest.raises(ValidationError, match="pl must be provided"):
            gridfill(base, gridtype="reduced_gaussian")

        with pytest.raises(ValidationError, match="not both"):
            gridfill_vector(u, v, mask=mask2, mask_u=mask2)
        with pytest.raises(ValidationError, match="GridFillPlan instance"):
            gridfill_vector(u, v, plan="bad")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="does not match"):
            gridfill_vector(u, v, mask=np.zeros_like(mask2), plan=plan_harm)
        with pytest.raises(ValidationError, match="mask_u/mask_v cannot"):
            gridfill_vector(u, v, mask_u=mask2, plan=plan_harm)
        assert np.isfinite(gridfill_vector(u, v, plan=plan_harm)[0]).all()
        with pytest.raises(ValidationError, match="pl must be provided"):
            gridfill_vector(u, v, gridtype="reduced_gaussian")
        # mask_u preview branch in gridfill_vector
        assert np.isfinite(
            gridfill_vector(u, v, mask_u=mask2, method="harmonic", gridtype="regular")[0]
        ).all()

        # Single non-finite slice in poisson batch triggers per-slice _slice_global_valid_mean
        b_p = np.stack([base, base.copy()])
        b_p[0, 3, 4] = np.nan
        b_p[1, 3, 4] = np.inf
        out_bp = gridfill(b_p, method="poisson", init="global_mean", gridtype="regular")
        assert np.isfinite(out_bp).all()


class TestSpharmAndReducedEdgeCoverage:
    """Cover validation, layout, nt==0 empty batch, and low-level helpers."""

    def test_spherical_harmonics_validation_and_empty_batches(self):
        # Module-level validators
        assert sh_mod._validate_layout("AUTO") == "auto"
        with pytest.raises(ValidationError, match="layout"):
            sh_mod._validate_layout("bad")
        with pytest.raises(ValidationError, match="lat_order"):
            sh_mod._validate_lat_order("bad")
        with pytest.raises(ValidationError, match="missing_policy"):
            sh_mod._validate_missing_policy("bad")
        with pytest.raises(ValidationError, match="mapping"):
            sh_mod._validate_gridfill_kwargs([1, 2])  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="return_info=True"):
            sh_mod._merge_gridfill_kwargs({"return_info": True}, None)

        assert sh_mod._has_missing_or_nonfinite(np.array(["a", "b"], dtype=object)) is False
        ma_bad = np.ma.array([1.0, 2.0], mask=[True, False])
        assert sh_mod._has_missing_or_nonfinite(ma_bad) is True

        # lat errors
        with pytest.raises(ValidationError, match="rank 1"):
            sh_mod._resolve_lat_order(4, "auto", np.zeros((2, 2)))
        with pytest.raises(ValidationError, match="finite"):
            sh_mod._resolve_lat_order(4, "auto", np.array([1.0, np.nan, 3.0, 4.0]))
        with pytest.raises(ValidationError, match="strictly monotonic"):
            sh_mod._resolve_lat_order(4, "auto", np.array([0.0, 2.0, 1.0, 3.0]))
        with pytest.raises(ValidationError, match="north_to_south"):
            sh_mod._resolve_lat_order(4, "north_to_south", np.array([-3.0, -1.0, 1.0, 3.0]))
        with pytest.raises(ValidationError, match="south_to_north"):
            sh_mod._resolve_lat_order(4, "south_to_north", np.array([3.0, 1.0, -1.0, -3.0]))

        assert sh_mod._input_public_real_dtype(np.zeros(2, dtype=np.float32)) == np.float32
        assert sh_mod._input_public_real_dtype(np.zeros(2, dtype=np.float64)) == np.float64
        assert sh_mod._infer_ntrunc_from_spec_size(0, 5) is None
        assert sh_mod._infer_ntrunc_from_spec_size(5, 5) is None
        assert sh_mod._infer_ntrunc_from_spec_size(21, 3) is None

        # _resolve_spectral_layout branches
        with pytest.raises(ValidationError, match="rank 1"):
            sh_mod._resolve_spectral_layout(np.array(1.0 + 0j), "auto", 5, "op")
        assert sh_mod._resolve_spectral_layout(np.zeros((2, 10), dtype=np.complex128), "c", 5, "op") == (
            "c",
            3,
            (2,),
        )
        with pytest.raises(ValidationError, match="invalid triangular"):
            sh_mod._resolve_spectral_layout(np.zeros((2, 5), dtype=np.complex128), "c", 5, "op")
        with pytest.raises(ValidationError, match="ntrunc too large"):
            sh_mod._resolve_spectral_layout(np.zeros((2, 28), dtype=np.complex128), "c", 5, "op")
        with pytest.raises(ValidationError, match="invalid triangular"):
            sh_mod._resolve_spectral_layout(np.zeros((5, 2), dtype=np.complex128), "legacy", 5, "op")
        with pytest.raises(ValidationError, match="ntrunc too large"):
            sh_mod._resolve_spectral_layout(np.zeros((28, 2), dtype=np.complex128), "legacy", 5, "op")
        assert (
            sh_mod._resolve_spectral_layout(np.zeros((21, 10), dtype=np.complex128), "auto", 5, "op")[0]
            == "legacy"
        )
        assert (
            sh_mod._resolve_spectral_layout(np.zeros((10, 21), dtype=np.complex128), "auto", 5, "op")[0]
            == "c"
        )
        assert (
            sh_mod._resolve_spectral_layout(
                np.asfortranarray(np.zeros((10, 10), dtype=np.complex128)), "auto", 5, "op"
            )[0]
            == "legacy"
        )
        with pytest.raises(ValidationError, match="ntrunc too large"):
            sh_mod._resolve_spectral_layout(np.zeros((28, 5), dtype=np.complex128), "auto", 5, "op")
        with pytest.raises(ValidationError, match="invalid triangular"):
            sh_mod._resolve_spectral_layout(np.zeros((5, 7), dtype=np.complex128), "auto", 5, "op")

        restored = sh_mod._restore_spectral_nd(
            np.zeros((2, 6), dtype=np.complex128), "c", (2,), output_dtype=np.dtype(np.complex64)
        )
        assert restored.dtype == np.complex64

        # _call_backend error wrapping
        def boom():
            raise ValueError("fail")

        with pytest.raises(SpherepackError, match="myop failed"):
            sh_mod._call_backend(boom, operation_name="myop")

        # Spharmt properties, repr, layout errors, and nt == 0 across ALL methods
        tx = Spharmt(16, 8, gridtype="regular", legfunc="computed")
        assert "Spharmt(16, 8" in repr(tx)
        assert tx._input_public_real_dtype(np.zeros(2, dtype=np.float32)) == np.float32
        assert tx._public_complex_dtype(np.zeros(2, dtype=np.float32)) == np.complex64

        tx_c = Spharmt(16, 8, gridtype="regular", layout="c")
        with pytest.raises(ValidationError, match="trailing grid shape"):
            tx_c.grdtospec(np.zeros((8, 16, 2)))
        tx_leg = Spharmt(16, 8, gridtype="regular", layout="legacy")
        with pytest.raises(ValidationError, match="needs an array of size"):
            tx_leg.grdtospec(np.zeros((2, 8, 16)))

        # Square layout="auto" F-order vs C-order
        tx_sq = Spharmt(8, 8, gridtype="regular", layout="auto")
        assert tx_sq._resolve_grid_layout(np.asfortranarray(np.zeros((8, 8, 8))), "op")[0] == "legacy"
        assert tx_sq._resolve_grid_layout(np.zeros((8, 8, 8)), "op")[0] == "c"
        with pytest.raises(ValidationError, match="needs an array of size"):
            tx_sq._resolve_grid_layout(np.zeros((3, 5, 7)), "op")

        # Legacy shape helper branches
        s_2d = np.zeros((2, 36), dtype=np.complex128)
        assert tx_c._validate_spectral_data(s_2d, "op")[0] == 2
        assert tx_c._restore_grid_shape(np.zeros((2, 8, 16)), (2,)).shape == (2, 8, 16)
        assert tx_leg._restore_spectral_shape(np.zeros((2, 36), dtype=np.complex128), (2,)).shape == (36, 2)

        # All nt == 0 paths on Spharmt
        g0 = np.empty((0, 8, 16), dtype=np.float64)
        s0 = np.empty((0, 36), dtype=np.complex128)
        assert tx.grdtospec(g0).shape == (0, 36)
        assert tx.spectogrd(s0).shape == (0, 8, 16)
        pa0, pb0 = tx._spectogrd_pair(s0, s0)
        assert pa0.shape == (0, 8, 16) and pb0.shape == (0, 8, 16)
        s0_32 = np.empty((0, 36), dtype=np.complex64)
        pa0_32, _ = tx._spectogrd_pair(s0_32, s0_32)
        assert pa0_32.dtype == np.float32
        va0, da0 = tx.getvrtdivspec(g0, g0)
        assert va0.shape == (0, 36) and da0.shape == (0, 36)
        assert tx.getvrtspec(g0, g0).shape == (0, 36)
        assert tx.getdivspec(g0, g0).shape == (0, 36)
        ua0, va1 = tx.getuv(s0, s0)
        assert ua0.shape == (0, 8, 16) and va1.shape == (0, 8, 16)
        ga0, gb0 = tx.getgrad(s0)
        assert ga0.shape == (0, 8, 16) and gb0.shape == (0, 8, 16)
        psi0, chi0 = tx.getpsichi(g0, g0)
        assert psi0.shape == (0, 8, 16) and chi0.shape == (0, 8, 16)
        assert tx.getpsi(g0, g0).shape == (0, 8, 16)
        assert tx.getchi(g0, g0).shape == (0, 8, 16)
        psis0, chis0 = tx.getpsichispec(g0, g0)
        assert psis0.shape == (0, 36) and chis0.shape == (0, 36)
        assert tx.getpsispec(g0, g0).shape == (0, 36)
        assert tx.getchispec(g0, g0).shape == (0, 36)
        assert tx.specsmooth(g0, np.ones(8)).shape == (0, 8, 16)
        assert tx.lap(s0).shape == (0, 36)
        assert tx.invlap(s0).shape == (0, 36)

        # Direct getpsispec/getchispec with explicit missing_policy, gridfill_plan, _getuv_spec_component invalid component, & SpharmTransform properties
        u, v = _make_smooth_wind(8, 16)
        assert np.isfinite(tx.getpsispec(u, v, missing_policy="ignore")).all()
        assert np.isfinite(tx.getchispec(u, v, missing_policy="ignore")).all()
        assert np.isfinite(tx.getpsi(u, v, missing_policy="ignore")).all()
        assert np.isfinite(tx.getchi(u, v, missing_policy="ignore")).all()
        with pytest.raises(ValidationError, match="gridfill_plan mask must have shape"):
            tx.gridfill_plan(np.zeros((2, 2), dtype=bool))
        assert isinstance(tx.gridfill_plan(np.zeros((8, 16), dtype=bool)), GridFillPlan)
        with pytest.raises(ValidationError, match="invalid component"):
            tx._getuv_spec_component(np.zeros(36, dtype=np.complex128), "bad", "op")
        u_nt0, v_nt0 = tx._getuv_spec_component(np.empty((0, 36), dtype=np.complex128), "vrt", "op")
        assert u_nt0.shape == (0, 8, 16) and v_nt0.shape == (0, 8, 16)

        # regrid nt == 0 & ntrunc=None & precision='double' vs 'auto'
        tx_dst = Spharmt(12, 6, gridtype="regular")
        f = _make_smooth_scalar(8, 16)
        r_none = regrid(tx, tx_dst, f, ntrunc=None)
        assert r_none.shape == (6, 12)
        r0 = regrid(tx, tx_dst, g0)
        assert r0.shape == (0, 6, 12)

        # Invalid paired input shapes
        with pytest.raises(ValidationError, match="same shape"):
            tx._prepare_paired_grid_inputs(np.zeros((8, 16)), np.zeros((2, 8, 16)), "op")
        with pytest.raises(ValidationError, match="same shape|same truncation"):
            tx._prepare_paired_spectral_inputs(
                np.zeros(36, dtype=np.complex128), np.zeros(28, dtype=np.complex128), "op"
            )
        with pytest.raises(ValidationError, match="same shape|consistent batch"):
            tx._prepare_paired_spectral_inputs(
                np.zeros((2, 36), dtype=np.complex128), np.zeros((3, 36), dtype=np.complex128), "op"
            )

    def test_reduced_gaussian_validation_empty_batches_and_wrappers(self):
        pl, lats, rg_f = _make_reduced_grid_spec(8)
        npts = int(pl.sum())
        rg = ReducedGaussianSpharmt(pl, lat=lats, precision="double")
        rg_single = ReducedGaussianSpharmt(pl, lat=lats, precision="single")

        # _resolve_grid_layout branches
        rg_c = ReducedGaussianSpharmt(pl, lat=lats, layout="c")
        with pytest.raises(ValidationError, match="packed trailing dimension"):
            rg_c.grdtospec(np.zeros((npts, 2)))
        rg_leg = ReducedGaussianSpharmt(pl, lat=lats, layout="legacy")
        with pytest.raises(ValidationError, match="packed first dimension"):
            rg_leg.grdtospec(np.zeros((2, npts)))
        assert rg_leg.grdtospec(np.zeros((npts, 2))).shape[1] == 2

        # F-order square & C-order square npoints x npoints under layout="auto"
        assert rg._resolve_grid_layout(np.asfortranarray(np.zeros((npts, npts))), "op") == ("legacy", (npts,))
        assert rg._resolve_grid_layout(np.zeros((npts, npts)), "op") == ("c", (npts,))
        with pytest.raises(ValidationError, match="packed dimension"):
            rg._resolve_grid_layout(np.zeros((3, 5)), "op")

        # Paired & shape helpers
        with pytest.raises(ValidationError, match="same shape"):
            rg._validate_paired_grid_data(np.zeros((2, npts)), np.zeros((3, npts)), "op")
        with pytest.raises(ValidationError, match="same shape"):
            rg._prepare_paired_grid_inputs(np.zeros(npts), np.zeros((2, npts)), "op")
        with pytest.raises(ValidationError, match="consistent dimensions"):
            rg._prepare_paired_grid_inputs(
                np.asfortranarray(np.zeros((npts, npts))), np.zeros((npts, npts)), "op"
            )
        assert (
            rg._restore_grid_output(
                np.zeros((2, npts), dtype=np.float64), "c", (2,), output_dtype=np.dtype(np.float32)
            ).dtype
            == np.float32
        )
        # Paired spectral with same shape (3, 6) but F-contiguous vs C-contiguous -> differing resolved dimensions
        with pytest.raises(ValidationError, match="consistent dimensions"):
            rg._validate_paired_spectral_data(
                np.asfortranarray(np.zeros((3, 6), dtype=np.complex128)),
                np.zeros((3, 6), dtype=np.complex128),
                "op",
            )
        # Legacy grid shape mismatch with auto vs C
        with pytest.raises(ValidationError, match="same shape"):
            rg._validate_paired_spectral_data(
                np.zeros(10, dtype=np.complex128), np.zeros(15, dtype=np.complex128), "op"
            )
        with pytest.raises(ValidationError, match="same shape|consistent dimensions"):
            rg._validate_paired_spectral_data(
                np.zeros((2, 10), dtype=np.complex128), np.zeros((2, 15), dtype=np.complex128), "op"
            )

        assert (
            rg._restore_spectral_shape(np.zeros((36, 2), dtype=np.complex64), (2,), output_dtype=None).dtype
            == np.complex128
        )
        assert (
            rg_single._restore_spectral_shape(
                np.zeros((36, 2), dtype=np.complex128), (2,), output_dtype=None
            ).dtype
            == np.complex64
        )
        assert (
            rg._restore_grid_shape(np.zeros((npts, 2), dtype=np.float32), (2,), output_dtype=None).dtype
            == np.float64
        )
        assert (
            rg_single._restore_grid_shape(
                np.zeros((npts, 2), dtype=np.float64), (2,), output_dtype=None
            ).dtype
            == np.float32
        )

        # Direct internal legacy helper wrappers (C and F layouts)
        g_2d = np.tile(rg_f[:, None], (1, 2))
        spec_2d = rg._analyze_scalar(g_2d, ntrunc=5)
        assert spec_2d.shape[1] == 2
        assert rg._synthesize_scalar(spec_2d, ntrunc=5).shape == (npts, 2)
        pa, pb = rg._synthesize_scalar_pair(spec_2d, spec_2d, ntrunc=5)
        assert pa.shape == (npts, 2) and pb.shape == (npts, 2)
        vs, ds = rg._analyze_wind(g_2d, g_2d, ntrunc=5)
        assert vs.shape[1] == 2 and ds.shape[1] == 2
        assert rg._analyze_vorticity(g_2d, g_2d, ntrunc=5).shape[1] == 2
        assert rg._analyze_divergence(g_2d, g_2d, ntrunc=5).shape[1] == 2
        dlam, dphi = rg._synthesize_gradient(spec_2d, ntrunc=5)
        assert dlam.shape == (npts, 2) and dphi.shape == (npts, 2)
        au, av, bu, bv = rg._synthesize_gradient_pair(spec_2d, spec_2d, ntrunc=5)
        assert au.shape == (npts, 2) and bv.shape == (npts, 2)
        assert rg._invlap(vs).shape == vs.shape

        # gridfill_plan bad mask shape
        with pytest.raises(ValidationError, match="gridfill_plan mask must have shape"):
            rg.gridfill_plan(np.zeros((2, npts), dtype=bool))

        # All nt == 0 empty-batch paths on ReducedGaussianSpharmt
        rg0 = np.empty((0, npts), dtype=np.float64)
        rs0 = np.empty((0, 36), dtype=np.complex128)
        assert rg.grdtospec(rg0).shape == (0, 36)
        assert rg.spectogrd(rs0).shape == (0, npts)
        rpa0, rpb0 = rg._spectogrd_pair(rs0, rs0)
        assert rpa0.shape == (0, npts) and rpb0.shape == (0, npts)
        rva0, rda0 = rg.getvrtdivspec(rg0, rg0)
        assert rva0.shape == (0, 36) and rda0.shape == (0, 36)
        assert rg.getvrtspec(rg0, rg0).shape == (0, 36)
        assert rg.getdivspec(rg0, rg0).shape == (0, 36)
        rua0, rva1 = rg.getuv(rs0, rs0)
        assert rua0.shape == (0, npts) and rva1.shape == (0, npts)
        rga0, rgb0 = rg.getgrad(rs0)
        assert rga0.shape == (0, npts) and rgb0.shape == (0, npts)
        # Standalone lap invalid rsphere & _call_backend ValidationError pass-through
        with pytest.raises(ValidationError, match="positive number"):
            ss.lap(np.zeros(6, dtype=np.complex128), rsphere="bad")  # type: ignore[arg-type]

        def raise_val():
            raise ValidationError("v")

        with pytest.raises(ValidationError, match="v"):
            sh_mod._call_backend(raise_val, operation_name="op")

        ga0, ga1, gb0, gb1 = rg.getgrad_pair(rs0, rs0)
        assert ga0.shape == (0, npts) and gb1.shape == (0, npts)
        assert rg._invlapspec(rs0, "invlapspec").shape == (0, 36)
        assert rg.lapspec(rs0).shape == (0, 36)
        assert rg.lap(rs0).shape == (0, 36)
        _, _, ps_pair, _ = rg._psichi_spec_2d(np.empty((0, npts)), np.empty((0, npts)), 5, None, "op")
        assert ps_pair[0].shape == (0, 21)
        _, _, ps_one, _ = rg._psichi_spec_2d(np.empty((0, npts)), np.empty((0, npts)), 5, "psi", "op")
        assert ps_one.shape == (0, 21)
        rp0, rc0 = rg.getpsichi(rg0, rg0)
        assert rp0.shape == (0, npts) and rc0.shape == (0, npts)
        rps0, rcs0 = rg.getpsichispec(rg0, rg0)
        assert rps0.shape == (0, 36) and rcs0.shape == (0, 36)
        assert rg.getpsispec(rg0, rg0).shape == (0, 36)
        assert rg.getchispec(rg0, rg0).shape == (0, 36)
        assert rg.getpsi(rg0, rg0).shape == (0, npts)
        assert rg.getchi(rg0, rg0).shape == (0, npts)
        assert rg.specsmooth(rg0, np.ones(8)).shape == (0, npts)

        # Smoke test public version attribute
        assert isinstance(ss.__version__, str)


def test_ntrunc_zero_scalar_and_vector_transforms() -> None:
    """Verify ntrunc=0 scalar and vector transforms across grid types, legfunc modes, and dtypes."""
    nlon, nlat = 64, 32
    for gridtype in ("gaussian", "regular"):
        for legfunc in ("stored", "computed"):
            s = Spharmt(nlon, nlat, gridtype=gridtype, legfunc=legfunc)
            for dtype, rtol, atol in (
                (np.float32, 1e-5, 1e-5),
                (np.float64, 1e-11, 1e-12),
            ):
                g = np.full((nlat, nlon), 2.5, dtype=dtype)
                spec = s.grdtospec(g, ntrunc=0)
                assert spec.shape == (1,)
                back = s.spectogrd(spec)
                np.testing.assert_allclose(back, g, rtol=rtol, atol=atol)

                u = np.full((nlat, nlon), 1.25, dtype=dtype)
                v = np.full((nlat, nlon), -0.75, dtype=dtype)
                vrt, div = s.getvrtdivspec(u, v, ntrunc=0)
                assert vrt.shape == (1,) and div.shape == (1,)
                np.testing.assert_allclose(vrt, 0.0, rtol=0.0, atol=atol)
                np.testing.assert_allclose(div, 0.0, rtol=0.0, atol=atol)
                np.testing.assert_allclose(s.getvrtspec(u, v, ntrunc=0), 0.0, rtol=0.0, atol=atol)
                np.testing.assert_allclose(s.getdivspec(u, v, ntrunc=0), 0.0, rtol=0.0, atol=atol)
                ru, rv = s.getuv(vrt, div)
                np.testing.assert_allclose(ru, 0.0, rtol=0.0, atol=atol)
                np.testing.assert_allclose(rv, 0.0, rtol=0.0, atol=atol)

    pl = np.array([16, 20, 20, 16], dtype=np.int32)
    for legfunc in ("stored", "computed"):
        rg = ReducedGaussianSpharmt(pl, legfunc=legfunc)
        g_rg = np.full(rg.npoints, 2.5, dtype=np.float64)
        spec_rg = rg.grdtospec(g_rg, ntrunc=0)
        assert spec_rg.shape == (1,)
        np.testing.assert_allclose(rg.spectogrd(spec_rg), g_rg, rtol=1e-11, atol=1e-12)
        u_rg = np.full(rg.npoints, 1.25, dtype=np.float64)
        v_rg = np.full(rg.npoints, -0.75, dtype=np.float64)
        vrt_rg, div_rg = rg.getvrtdivspec(u_rg, v_rg, ntrunc=0)
        assert vrt_rg.shape == (1,) and div_rg.shape == (1,)
        ru_rg, rv_rg = rg.getuv(vrt_rg, div_rg)
        np.testing.assert_allclose(ru_rg, 0.0, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(rv_rg, 0.0, rtol=0.0, atol=1e-12)
