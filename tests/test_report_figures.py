"""Smoke tests of tools/report_figures.py on small synthetic files."""
import datetime as dt
import importlib.util
import os

import netCDF4
import numpy as np

import synth

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("report_figures",
                                              os.path.join(HERE, "..", "tools", "report_figures.py"))
rf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rf)

NY, NX = synth.NY, synth.NX
XC = np.arange(NX) * 1000.0 - 295000
YC = 8124000 - np.arange(NY) * 1000.0


def _grid(nc):
    nc.createDimension("Yc", NY); nc.createDimension("Xc", NX)
    nc.createVariable("Xc", "f4", ("Xc",))[:] = XC
    nc.createVariable("Yc", "f4", ("Yc",))[:] = YC


def write_daily(out, end, rng):
    p = rf.daily_path(out, end)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with netCDF4.Dataset(p, "w") as nc:
        nc.createDimension("time", 1)
        _grid(nc)
        lat = np.linspace(70, 60, NY)[:, None] * np.ones((1, NX))
        nc.createVariable("latitude", "f4", ("Yc", "Xc"))[:] = lat
        tot = np.where(rng.random((NY, NX)) < 0.5, rng.lognormal(1, 1, (NY, NX)), 0).astype(np.float32)
        tot[:2, :2] = np.nan
        for name, data in (("total", tot), ("max_1h", tot / 3)):
            nc.createVariable(name, "f4", ("time", "Yc", "Xc"), fill_value=np.float32(np.nan))[0] = data
        nv = np.where(np.isfinite(tot), 24, 255).astype(np.uint8)
        nc.createVariable("n_valid", "u1", ("time", "Yc", "Xc"))[0] = np.where(np.isfinite(tot), 23, 0)
        nc.createVariable("n_wet_1", "u1", ("time", "Yc", "Xc"), fill_value=np.uint8(255))[0] = \
            np.where(np.isfinite(tot), np.clip(np.nan_to_num(tot) // 2, 0, 24), 255).astype(np.uint8)
        for name in ("anaprop_hours", "n_outage", "n_sat_removed", "n_speckle_removed", "persistent_echo"):
            nc.createVariable(name, "u1", ("time", "Yc", "Xc"))[0] = (rng.random((NY, NX)) < 0.05)
        q = np.zeros((NY, NX), np.uint8); q[5, 5] = 1; q[6, 6] = 4
        nc.createVariable("qc_static", "u1", ("time", "Yc", "Xc"))[0] = q
        nc.window_start = f"{end - dt.timedelta(hours=24):%Y-%m-%dT%H:%M:%SZ}"
        nc.n_hours_rejected = 1
        nc.n_hours_window = 24
    pn = rf.norm_path(out, end)
    os.makedirs(os.path.dirname(pn), exist_ok=True)
    with netCDF4.Dataset(pn, "w") as nc:
        nc.createDimension("time", 1)
        _grid(nc)
        z = rng.standard_normal((NY, NX)).astype(np.float32)
        nc.createVariable("total_z", "f4", ("time", "Yc", "Xc"), fill_value=np.float32(np.nan))[0] = z
        nc.createVariable("total_pct", "f4", ("time", "Yc", "Xc"), fill_value=np.float32(np.nan))[0] = \
            0.5 + 0.1 * z


def write_static(out):
    d = os.path.join(out, "static"); os.makedirs(d, exist_ok=True)
    with netCDF4.Dataset(os.path.join(d, "epoch_05_201708-202507.nc"), "w") as nc:
        _grid(nc)
        nc.createDimension("node", 2); nc.createDimension("nchar", 5)
        nc.createVariable("node", "S1", ("node", "nchar"))[:] = netCDF4.stringtochar(np.array(["noand", "nober"], "S5"))
        cov = np.ones((NY, NX), np.float32); cov[:2, :2] = 0
        nc.createVariable("coverage", "f4", ("Yc", "Xc"))[:] = cov
        nc.createVariable("ratio_az", "f4", ("Yc", "Xc"))[:] = np.linspace(0.3, 3, NY * NX).reshape(NY, NX)
        q = np.zeros((NY, NX), np.uint8); q[3, 3] = 1; q[4, 4] = 2; q[7, 7] = 36
        nc.createVariable("qc_static", "u1", ("Yc", "Xc"))[:] = q
        fp = np.zeros((2, NY, NX), np.uint8); fp[0, 10:, 10:] = 2; fp[0, 8:10, :3] = 1
        nc.createVariable("footprint", "u1", ("node", "Yc", "Xc"))[:] = fp
        nc.epoch = 5; nc.first_month = "201708"; nc.last_month = "202507"


def test_all_commands(tmp_path):
    out, root = str(tmp_path / "out"), str(tmp_path / "root")
    rng = np.random.default_rng(1)
    for end in (dt.datetime(2021, 12, 31, 6), dt.datetime(2022, 1, 1, 6), dt.datetime(2022, 1, 2, 6)):
        write_daily(out, end, rng)
    write_static(out)
    for day in (dt.date(2022, 1, 1), dt.date(2022, 1, 2)):
        synth.make_day(root, day)
    figs = tmp_path / "figs"; figs.mkdir()
    base = ["--out", out, "--root", root]
    assert rf.main(base + ["qmaps", "--epoch", "5", "--radar", "noand", "--png", str(figs / "q.png")]) == 0
    assert rf.main(base + ["window", "--end", "2022-01-02T06", "--png", str(figs / "w.png")]) == 0
    assert rf.main(base + ["compare", "--end", "2022-01-02T06", "--lat", "71.0", "--lon", "3.0",
                           "--size", "30", "--png", str(figs / "c.png")]) == 0
    assert rf.main(base + ["qcstats", "--step", "1", "--png", str(figs / "s.png")]) == 0
    assert rf.main(base + ["clim", "--png", str(figs / "m.png")]) == 0
    assert rf.main(base + ["qmaps", "--epoch", "5", "--zoom", "70.5", "3.0", "10",
                           "--png", str(figs / "qz.png")]) == 0
    import csv
    sdir = os.path.join(out, "static")
    keys = ["month", "n_seen", "n_cov", "px_start_cov", "px_stop_cov", "wet_0.1", "wet_0.5", "wet_1",
            "wet_5", "wet_intensity", "n_hot_pix", "absent_norsg"]
    with open(os.path.join(sdir, "monthly_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for m in ("202201", "202202", "202203"):
            w.writerow({k: (m if k == "month" else ("" if k == "absent_norsg" and m == "202201" else "5"))
                        for k in keys})
    with open(os.path.join(sdir, "epochs.csv"), "w", newline="") as fh:
        fh.write("epoch,first_month,last_month\n0,202201,202202\n1,202203,202203\n")
    assert rf.main(base + ["summary", "--png", str(figs / "sum.png")]) == 0
    assert rf.main(base + ["anaprop", "--case", "2022-01-02", "71.0", "3.0",
                           "--case", "2022-01-02T12", "71.0", "3.0", "--size", "20",
                           "--png", str(figs / "ana.png")]) == 0
    for f in ("q.png", "qz.png", "w.png", "c.png", "s.png", "s.csv", "m.png", "m.csv", "sum.png", "ana.png"):
        assert (figs / f).stat().st_size > 0, f
    rows = (figs / "s.csv").read_text().splitlines()
    assert rows[0].startswith("year,windows,frames_rejected_permille") and len(rows) == 3   # 2021, 2022


def test_helpers():
    assert rf.full_years({2009: 1, 2010: 365, 2011: 365, 2026: 330}) == [2010, 2011, 2026]
    assert [rf.ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22)] == \
        ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd"]
    assert np.isnan(rf.positive([0.0, 1.0])[0])
