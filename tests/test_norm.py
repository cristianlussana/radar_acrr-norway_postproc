import datetime as dt
import os

import netCDF4
import numpy as np

from acrr_norway import io, norm

NY, NX = 20, 30


def write_daily(out, end, total):
    p = os.path.join(out, "daily", f"{end:%Y}", f"{end:%m}", f"acrr_24h_{end:%Y%m%d%H}.nc")
    os.makedirs(os.path.dirname(p), exist_ok=True)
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
        v = nc.createVariable("total", "f4", ("time", "Yc", "Xc"), fill_value=np.float32(np.nan))
        v[0] = total


def test_percentile_uniform_and_bias_invariant(tmp_path):
    out = str(tmp_path)
    rng = np.random.default_rng(3)
    d = dt.datetime(2021, 1, 1, 6)
    while d <= dt.datetime(2021, 4, 1, 6):
        x = np.where(rng.random((NY, NX)) < 0.5, rng.lognormal(1.0, 1.0, (NY, NX)), 0.0)
        x[:, :15] *= 2.0                      # west half: radar calibrated 2x too high
        x[0, 0] = np.nan
        write_daily(out, d, x.astype(np.float32))
        d += dt.timedelta(days=1)
    norm.build_hist(2021, out)
    with netCDF4.Dataset(norm.hist_path(out, 2021)) as nc:
        assert nc["n_days"][:].sum() == 90 and nc.year == 2021
    norm.normalise_month(2021, 2, out, exclude=set())
    pw, pe = [], []
    for f in sorted(os.listdir(os.path.join(out, "norm", "2021", "02"))):
        with netCDF4.Dataset(os.path.join(out, "norm", "2021", "02", f)) as nc:
            nc.set_auto_mask(False)
            p = nc["total_pct"][0]
            assert np.isnan(p[0, 0]) and np.isfinite(p[1:, 1:]).all()
            assert 0.4 < np.nanmean(nc["p_wet_ref"][0]) < 0.6
            z = nc["total_z"][0]
            assert np.nanmax(np.abs(z)) < 4
            pw.append(p[:, :15].ravel()); pe.append(p[:, 15:].ravel())
    pw, pe = np.concatenate(pw), np.concatenate(pe)
    pw, pe = pw[np.isfinite(pw)], pe[np.isfinite(pe)]
    # wet part uniform on (p_dry, 1): median of wet percentiles ~ 0.75 in both halves
    assert abs(np.median(pw[pw > 0.5]) - np.median(pe[pe > 0.5])) < 0.03
    assert abs(np.median(pw[pw > 0.5]) - 0.75) < 0.05
    # the 2x calibration bias disappears: same distribution in both halves
    assert abs(np.mean(pw) - np.mean(pe)) < 0.02


def test_exclude_years_and_epochs(tmp_path):
    out = str(tmp_path)
    for y in (2019, 2020, 2021):
        for day in range(1, 29):
            write_daily(out, dt.datetime(y, 2, day, 6), np.full((NY, NX), float(y - 2018), np.float32))
        norm.build_hist(y, out)
    cache = {}
    ref, used = norm.reference(out, 2020, norm.dekad_of(dt.date(2020, 2, 10)), [], {2021}, cache)
    assert {u[0] for u in used} == {2019, 2020}
    epochs = [("201901", "201912"), ("202001", "202112")]
    ref, used = norm.reference(out, 2020, norm.dekad_of(dt.date(2020, 2, 10)), epochs, set(), cache)
    assert {u[0] for u in used} == {2020, 2021}
