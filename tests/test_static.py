import datetime as dt
import os

import netCDF4
import numpy as np

from acrr_norway import scan, static
from synth import make_day

NY, NX = 60, 50
FOOT = (slice(40, 55), slice(30, 45))     # becomes 0 mm when "nohgb" is absent
NODATA = (slice(10, 25), slice(30, 45))   # becomes no-data when "nosmn" is absent
CLUTTER = (20, 10)
HOT = (30, 20)


def test_epoch_helpers():
    T = 10
    seen = np.zeros((T, 64), bool)
    seen[:, :32] = True               # always covered
    seen[5:, 32:48] = True            # new from month 5
    seen[3, :16] = False              # one-month outage: ignored
    packed = np.packbits(seen, axis=1)
    onset, end = static.stable_onsets(packed, 64)
    assert onset[5] == 16 and onset[0] == 32 and onset[1:5].sum() == 0
    assert end.sum() == 0
    months = [f"2022{m:02d}" for m in range(1, 11)]
    static.EPOCH_MIN_PX, old = 10, static.EPOCH_MIN_PX
    try:
        assert static.epoch_boundaries(months, onset, end) == [0, 5]
    finally:
        static.EPOCH_MIN_PX = old


def test_static_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(static, "EPOCH_MIN_PX", 100)
    monkeypatch.setattr(static, "FORCED_BOUNDARIES", ())
    root, out = str(tmp_path / "root"), str(tmp_path / "out")
    small = np.zeros((NY, NX), bool)
    small[:, :8] = True                   # months 1-5: west strip not covered
    big = np.zeros((NY, NX), bool)
    big[:, :2] = True
    for m in range(1, 10):
        for d in range(1, 9):
            day = dt.date(2022, m, d)
            i = m * 10 + d
            hgb_absent = i % 2 == 0
            smn_absent = i % 3 == 0

            def modify(a, hgb_absent=hgb_absent):
                if hgb_absent:
                    a[:, FOOT[0], FOOT[1]] = 0
                a[:, CLUTTER[0], CLUTTER[1]] = 3.0
                a[::5, HOT[0], HOT[1]] = 100.0
                return a
            nodes = ["nober"] + ([] if hgb_absent else ["nohgb"]) + ([] if smn_absent else ["nosmn"])
            nocov = (small if m < 6 else big).copy()
            if smn_absent:
                nocov[NODATA] = True
            make_day(root, day, ny=NY, nx=NX, nodes=",".join(nodes), nocov=nocov, modify=modify)
        scan.scan_month(2022, m, root, out)
    assert static.analyze(out) == 0
    sdir = os.path.join(out, "static")
    rows = list(open(os.path.join(sdir, "epochs.csv")))
    assert len(rows) == 3                  # header + 2 epochs (coverage grows in June)
    f = sorted(x for x in os.listdir(sdir) if x.startswith("epoch_00"))[0]
    assert f == "epoch_00_202201-202205.nc"
    with netCDF4.Dataset(os.path.join(sdir, f)) as nc:
        nc.set_auto_mask(False)
        assert nc.scan_has_absent_valid == 1
        nodes = list(netCDF4.chartostring(nc["node"][:]))
        fp = nc["footprint"][nodes.index("nohgb")]
        assert (fp[FOOT[0], FOOT[1]] == 2).mean() > 0.8
        assert (fp == 2).sum() - (fp[FOOT[0], FOOT[1]] == 2).sum() < 20
        fp2 = nc["footprint"][nodes.index("nosmn")]
        assert (fp2[NODATA[0], NODATA[1]] == 1).mean() > 0.8
        qc = nc["qc_static"][:]
        assert qc[CLUTTER] & static.QC_CLUTTER
        assert qc[HOT] & static.QC_HOT
        assert ((qc & static.QC_CLUTTER) > 0).sum() < 10
        assert np.isnan(nc["freq_ge_0.1"][5, 3])   # not covered in epoch 0
        assert (nc["nearest_radar"][:] == -1).all()  # synthetic grid far from real radars
    assert os.path.exists(os.path.join(sdir, "monthly_summary.csv"))
    # step detection runs on the scans (synthetic grid lies outside all radar zones)
    from acrr_norway import steps
    assert steps.run(out) == 0
    assert open(os.path.join(sdir, "steps.csv")).read().startswith("radar,month,stat")


def test_footprint_only_for_active_radars():
    act = {"nohas": True, "norsg": False}
    assert static.footprint_allowed("nohas", act, 500, 60000)
    assert not static.footprint_allowed("norsg", act, 60000, 500)     # listed absent, not contributing
    assert not static.footprint_allowed("nohas", act, 100, 60000)     # too short an absence
    assert not static.footprint_allowed("nohas", act, 60000, 100)     # too few present hours
    assert not static.footprint_allowed("nober", act, 500, 60000)     # unknown -> not active
