import csv
import datetime as dt
import os

import netCDF4
import numpy as np

from acrr_norway import io, norm

NY, NX = 20, 30


def write_daily(out, end, total, max_1h=None, n_wet_1=None):
    p = os.path.join(out, "daily", f"{end:%Y}", f"{end:%m}", f"acrr_24h_{end:%Y%m%d%H}.nc")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if max_1h is None:
        max_1h = np.where(total > 0, np.minimum(total / 3, io.LEVEL_MAX), 0).astype(np.float32)
    if n_wet_1 is None:
        n_wet_1 = np.where(np.isfinite(total), np.clip(total // 2, 0, 24), 255).astype(np.uint8)
    with netCDF4.Dataset(p, "w") as nc:
        nc.createDimension("time", 1); nc.createDimension("nv", 2)
        nc.createDimension("Yc", NY); nc.createDimension("Xc", NX)
        nc.createVariable("time", "i8", ("time",))[:] = [io.to_sec(end)]
        nc.createVariable("time_bnds", "i8", ("time", "nv"))[:] = [[io.to_sec(end) - 86400, io.to_sec(end)]]
        nc.createVariable("Xc", "f4", ("Xc",))[:] = np.arange(NX) * 1000.0
        nc.createVariable("Yc", "f4", ("Yc",))[:] = 7e6 - np.arange(NY) * 1000.0
        nc.createVariable("projection_utm", "i4").grid_mapping_name = "transverse_mercator"
        nc.createVariable("latitude", "f4", ("Yc", "Xc"))[:] = 60.0
        nc.createVariable("longitude", "f4", ("Yc", "Xc"))[:] = 10.0
        nc.createVariable("total", "f4", ("time", "Yc", "Xc"), fill_value=np.float32(np.nan))[0] = total
        nc.createVariable("max_1h", "f4", ("time", "Yc", "Xc"), fill_value=np.float32(np.nan))[0] = max_1h
        nc.createVariable("n_wet_1", "u1", ("time", "Yc", "Xc"), fill_value=np.uint8(255))[0] = n_wet_1


def test_percentile_uniform_and_bias_invariant(tmp_path):
    out = str(tmp_path)
    rng = np.random.default_rng(3)
    d = dt.datetime(2021, 1, 2, 6)                    # window starting 1 Jan
    while d <= dt.datetime(2021, 4, 1, 6):
        x = np.where(rng.random((NY, NX)) < 0.5, rng.lognormal(1.0, 1.0, (NY, NX)), 0.0)
        x[:, :15] *= 2.0                              # west half: radar calibrated 2x too high
        x[0, 0] = np.nan
        nw = np.where(x > 0, rng.integers(0, 12, (NY, NX)), 0)
        nw[:, :15] = np.minimum(nw[:, :15] + 3, 24)   # bias also shifts the duration counts
        write_daily(out, d, x.astype(np.float32), n_wet_1=np.where(np.isfinite(x), nw, 255).astype(np.uint8))
        d += dt.timedelta(days=1)
    norm.build_hist(2021, out)
    with netCDF4.Dataset(norm.hist_path(out, 2021)) as nc:
        assert nc["n_days"][:].sum() == 90 and nc.year == 2021
        assert set(nc.variables) >= {"counts_total", "counts_max_1h", "counts_n_wet_1"}
    norm.normalise_month(2021, 2, out, exclude=set())
    res = {v: ([], []) for v in ("total_pct", "max_1h_pct", "n_wet_1_pct")}
    for f in sorted(os.listdir(os.path.join(out, "norm", "2021", "02"))):
        with netCDF4.Dataset(os.path.join(out, "norm", "2021", "02", f)) as nc:
            nc.set_auto_mask(False)
            assert nc.variables_normalised == "total max_1h n_wet_1"
            p = nc["total_pct"][0]
            assert np.isnan(p[0, 0]) and np.isfinite(p[1:, 1:]).all()
            assert 0.4 < np.nanmean(nc["p_wet_ref"][0]) < 0.6
            assert np.nanmax(np.abs(nc["total_z"][0])) < 4
            for v, (w, e) in res.items():
                a = nc[v][0]
                w.append(a[:, :15].ravel()); e.append(a[:, 15:].ravel())
    for v, (w, e) in res.items():
        w, e = np.concatenate(w), np.concatenate(e)
        w, e = w[np.isfinite(w)], e[np.isfinite(e)]
        # the calibration bias disappears: same distribution in both halves
        assert abs(np.mean(w) - np.mean(e)) < 0.02, v
        assert abs(np.mean(w) - 0.5) < 0.05, v
    tw, te = (np.concatenate(x) for x in res["total_pct"])
    assert abs(np.nanmedian(tw[tw > 0.5]) - 0.75) < 0.05


def _static(out, epochs, covers, nears):
    """Minimal static epoch files: coverage and nearest_radar per epoch."""
    sdir = os.path.join(out, "static")
    os.makedirs(sdir, exist_ok=True)
    rows = []
    for k, ((a, b), cov, near) in enumerate(zip(epochs, covers, nears)):
        name = f"epoch_{k:02d}_{a}-{b}.nc"
        with netCDF4.Dataset(os.path.join(sdir, name), "w") as nc:
            nc.createDimension("Yc", NY); nc.createDimension("Xc", NX)
            nc.createVariable("coverage", "f4", ("Yc", "Xc"))[:] = cov
            v = nc.createVariable("nearest_radar", "i1", ("Yc", "Xc")); v[:] = near
            v.radars = "nohgb nosta"
        rows.append({"epoch": k, "first_month": a, "last_month": b, "file": name})
    with open(os.path.join(sdir, "epochs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def test_exclude_years_and_local_epochs(tmp_path):
    out = str(tmp_path)
    for y in (2019, 2020, 2021):
        for day in range(2, 29):
            write_daily(out, dt.datetime(y, 2, day, 6), np.full((NY, NX), float(y - 2018), np.float32))
        norm.build_hist(y, out)
    k = norm.dekad_of(dt.date(2020, 2, 10))
    cache = {}
    ref, used = norm.reference(out, "total", 2020, k, [], None, {2021}, cache)
    assert {u[0] for u in used} == {2019, 2020}
    # network change at 2020-01, but only in the east part (coverage gained there)
    cov0 = np.ones((NY, NX)); cov0[:, 20:] = 0
    cov1 = np.ones((NY, NX))
    near = np.zeros((NY, NX), np.int8)
    _static(out, [("201901", "201912"), ("202001", "202112")], [cov0, cov1], [near, near])
    epochs = norm.load_epochs(out)
    lid_e = norm.local_epochs(out, epochs, NY, NX)
    nby, nbx = norm.block_shape(NY, NX)
    lid_b = lid_e.reshape(2, nby, nbx)
    assert (lid_b[1][:, :4] == 0).all() and (lid_b[1][:, 4:] == 1).all()
    lid = norm.local_ids(out, epochs, NY, NX)
    ref, used = norm.reference(out, "total", 2020, k, epochs, lid, set(), {})
    refb = ref.reshape(nby, nbx, -1).sum(axis=2)
    # west blocks use 2019-2021 (3 years), east blocks only 2020-2021 (2 years)
    assert refb[0, 0] == 3 * refb[0, -1] / 2


def test_local_ids_with_steps(tmp_path, monkeypatch):
    out = str(tmp_path)
    cov = np.ones((NY, NX))
    near = np.zeros((NY, NX), np.int8)
    _static(out, [("201901", "202112")], [cov], [near])
    epochs = norm.load_epochs(out)
    nby, nbx = norm.block_shape(NY, NX)
    zone = np.array(["nohgb"] * (nby * nbx), dtype=object)
    zone[: nbx] = "nosta"                                  # first block row belongs to Stad
    monkeypatch.setattr(norm, "block_radar", lambda *a: zone)
    lid = norm.local_ids(out, epochs, NY, NX, xc=np.zeros(NX), yc=np.zeros(NY),
                         steps={"nosta": ["202006"]})
    a, b = lid.of("202005"), lid.of("202006")
    assert (a[:nbx] != b[:nbx]).all() and (a[nbx:] == b[nbx:]).all()
    assert (lid.of("201801") == lid.of("201901")).all()   # clamped before the first month
