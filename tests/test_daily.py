import datetime as dt
import os

import netCDF4
import numpy as np

from acrr_norway import daily, io, scan, static
from synth import make_day

NY, NX = 60, 50
FOOT = (slice(40, 55), slice(30, 45))   # nohgb false-zero footprint
CLUTTER = (20, 10)
HOT = (30, 20)
BLOB = (slice(5, 15), slice(30, 40))
INNER = (slice(6, 14), slice(31, 39))   # blob without its corners (wet 100 % of the month:
                                        # the static test may flag a corner as clutter)
LONE = (50, 47)
SAT = (30, 40)
PERSIST = (slice(8, 10), slice(45, 47)) # 2x2 clutter echo only on the 15th (not in static maps;
                                        # a single pixel would already be removed as speckle)
CONV = (slice(20, 25), slice(40, 45))   # 2-hour convective cell on the 15th
BAD_DAY, BAD_STEP = dt.date(2022, 1, 15), 12   # corrupted frame 2022-01-15T12


def build(root):
    for d in range(1, 21):
        day = dt.date(2022, 1, d)
        hgb_absent = d % 2 == 0

        def modify(a, hgb_absent=hgb_absent, day=day):
            a[:, :, 25:] = 0                   # dry east half
            a[:, BLOB[0], BLOB[1]] = 2.0
            a[:, FOOT[0], FOOT[1]] = 0.0 if hgb_absent else 1.0
            a[:, CLUTTER[0], CLUTTER[1]] = 3.0
            a[::5, HOT[0], HOT[1]] = 100.0
            if day == dt.date(2022, 1, 15):
                a[13, LONE[0], LONE[1]] = 5.0  # lone echo, hour ending 13 UTC
                a[10, SAT[0], SAT[1]] = 100.0  # isolated saturated pixel
                a[:, PERSIST[0], PERSIST[1]] = 6.0
                a[16:18, CONV[0], CONV[1]] = 20.0
                a[BAD_STEP, :, :] = 100.0      # corrupted frame
            return a
        nodes = "nober" + ("" if hgb_absent else ",nohgb")
        make_day(root, day, ny=NY, nx=NX, nodes=nodes, modify=modify)


def test_daily_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(static, "FORCED_BOUNDARIES", ())
    monkeypatch.setattr(static, "HOT_TOP_RATE", 0.01)   # one-month synthetic epoch
    # the synthetic blob is sharp-edged and never moves: by construction anaprop-like;
    # this test checks the other QC steps (anaprop has its own test below)
    monkeypatch.setattr(daily, "ANAPROP_ACTION", "none")
    root, out = str(tmp_path / "root"), str(tmp_path / "out")
    build(root)
    scan.scan_month(2022, 1, root, out)
    with netCDF4.Dataset(scan.out_paths(out, 2022, 1)[0]) as nc:
        assert nc.n_hours_rejected == 1                 # corrupted frame not accumulated
    assert static.analyze(out) == 0
    # window 2022-01-15T06 .. 2022-01-16T06 : nohgb absent on the 16th, present on the 15th
    windows = [(dt.datetime(2022, 1, 15, 6), dt.datetime(2022, 1, 16, 6)),
               (dt.datetime(2022, 1, 16, 6), dt.datetime(2022, 1, 17, 6))]
    assert daily.run_windows(windows, root, out, os.path.join(out, "static")) == 0
    p = daily.out_path(out, dt.datetime(2022, 1, 16, 6), 24)
    with netCDF4.Dataset(p) as nc:
        nc.set_auto_mask(False)
        assert nc.n_hours_window == 24 and nc.n_hours_rejected == 1
        assert "2022-01-15T12" in nc.rejected_hours
        nv = nc["n_valid"][0]
        tot = nc["total"][0]
        # static masks: clutter and hot pixel always missing
        assert nv[CLUTTER] == 0 and nv[HOT] == 0 and np.isnan(tot[CLUTTER])
        # blob: 23 valid hours x 2 mm
        assert nv[INNER].min() == 23
        np.testing.assert_allclose(tot[INNER], 46.0, rtol=0.02)
        # footprint: 16th 00-06 UTC nohgb absent -> missing (7 h ending 00..06)
        assert (nc["n_outage"][0][FOOT[0], FOOT[1]] == 7).mean() > 0.8
        assert (nv[FOOT[0], FOOT[1]] == 16).mean() > 0.8      # 23 - 7
        # lone echo removed, isolated saturated pixel missing
        assert nc["n_speckle_removed"][0][LONE] == 1 and tot[LONE] == 0
        assert nc["n_sat_removed"][0][SAT] == 1 and nv[SAT] == 22
        assert nc["n_wet_1"][0][INNER].min() == 23
        # persistent echo removed for the window, convective cell and blob edges kept
        assert (nc["persistent_echo"][0][PERSIST] == 1).all() and np.isnan(tot[PERSIST]).all()
        assert nc["persistent_echo"][0].sum() == 4
        np.testing.assert_allclose(tot[CONV[0], CONV[1]], 40.0, rtol=0.03)
        # blob wet every hour; the rejected hour 12 splits it: 07..11 (5 h) and 13..06 (18 h)
        assert nc["longest_spell"][0][INNER].min() == 18
        assert nc["n_spells"][0][INNER].max() == 2


def test_daily_file_is_cf_for_anemoi(tmp_path, monkeypatch):
    xr = __import__("pytest").importorskip("xarray")
    root, out = str(tmp_path / "root"), str(tmp_path / "out")
    for d in (3, 4):
        make_day(root, dt.date(2026, 12, d), ny=NY, nx=NX)
    daily.run_windows([(dt.datetime(2026, 12, 3, 6), dt.datetime(2026, 12, 4, 6))], root, out, None)
    ds = xr.open_dataset(daily.out_path(out, dt.datetime(2026, 12, 4, 6), 24))
    assert {"latitude", "longitude"} <= set(ds["total"].coords)
    assert str(ds.time.values[0])[:13] == "2026-12-04T06"
    assert ds["latitude"].attrs["standard_name"] == "latitude"
    for v in ("texture_mean", "stationarity_mean", "anaprop_hours"):
        assert v in ds


def test_anaprop_masked_rain_kept(tmp_path):
    """East: speckled clutter standing still all day; west: smooth rain moving east."""
    root, out = str(tmp_path / "root"), str(tmp_path / "out")
    ny, nx = 120, 100
    clut = np.random.default_rng(42)
    pattern = np.where(clut.random((ny, nx)) < 0.35, clut.gamma(0.8, 3, (ny, nx)), 0)
    yy, xx = np.mgrid[0:ny, 0:nx]
    for d in (3, 4):
        def modify(a, d=d):
            for k in range(a.shape[0]):
                t = (d - 3) * 24 + k
                cx = 10 + (t * 1.5) % 40
                r2 = (xx - cx) ** 2 + (yy - 60) ** 2
                a[k] = np.where(r2 < 20 ** 2, 1.5 * np.exp(-r2 / 300) + 0.2, 0)
                a[k][:, 60:] = pattern[:, 60:]
            return a
        make_day(root, dt.date(2026, 12, d), ny=ny, nx=nx, modify=modify)
    daily.run_windows([(dt.datetime(2026, 12, 3, 6), dt.datetime(2026, 12, 4, 6))], root, out, None)
    with netCDF4.Dataset(daily.out_path(out, dt.datetime(2026, 12, 4, 6), 24)) as nc:
        nc.set_auto_mask(False)
        ana = nc["anaprop_hours"][0]
        nv = nc["n_valid"][0]
        wet_clutter = pattern[:, 70:90] > 0.1
        assert np.median(ana[:, 70:90][wet_clutter]) >= 20       # clutter removed most hours
        assert np.isnan(nc["total"][0][:, 70:90][wet_clutter]).mean() > 0.9
        assert ana[40:80, 5:45].max() <= 1                       # moving rain kept
        assert nv[40:80, 5:45].min() >= 23
