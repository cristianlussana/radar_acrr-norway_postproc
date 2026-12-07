import datetime as dt
import os

import netCDF4
import numpy as np

from acrr_norway import scan, static
from synth import make_day

NY, NX = 60, 50
FOOT = (slice(40, 55), slice(30, 45))     # area seen only by "nohgb"
CLUTTER = (20, 10)
HOT = (30, 20)


def test_static_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(static, "EPOCH_DIFF_PX", 100)   # small synthetic grid
    root, out = str(tmp_path / "root"), str(tmp_path / "out")
    small = np.zeros((NY, NX), bool)
    small[:, :8] = True                   # first months: west strip not covered
    big = np.zeros((NY, NX), bool)
    big[:, :2] = True
    days = [dt.date(2022, 1, d) for d in range(1, 21)] + \
           [dt.date(2022, 2, d) for d in range(1, 21)] + \
           [dt.date(2022, 3, d) for d in range(1, 21)]
    for i, day in enumerate(days):
        absent = i % 2 == 0               # nohgb missing every second day

        def modify(a, absent=absent):
            if absent:
                a[:, FOOT[0], FOOT[1]] = 0
            a[:, CLUTTER[0], CLUTTER[1]] = 3.0
            a[::5, HOT[0], HOT[1]] = 100.0
            return a
        nodes = "nober,nosmn" if absent else "nober,nosmn,nohgb"
        make_day(root, day, ny=NY, nx=NX, nodes=nodes,
                 nocov=small if day.month < 3 else big, modify=modify)
    for m in (1, 2, 3):
        scan.scan_month(2022, m, root, out)
    assert static.analyze(out) == 0
    sdir = os.path.join(out, "static")
    rows = list(open(os.path.join(sdir, "epochs.csv")))
    assert len(rows) == 3                  # header + 2 epochs (coverage change in March)
    f = sorted(x for x in os.listdir(sdir) if x.startswith("epoch_00"))[0]
    with netCDF4.Dataset(os.path.join(sdir, f)) as nc:
        nc.set_auto_mask(False)
        assert nc.n_months == 2
        nodes = list(netCDF4.chartostring(nc["node"][:]))
        fp = nc["footprint"][nodes.index("nohgb")]
        inside = fp[FOOT[0], FOOT[1]].mean()
        outside = fp.sum() - fp[FOOT[0], FOOT[1]].sum()
        assert inside > 0.8 and outside < 20
        assert nc["flag_clutter"][CLUTTER] == 1
        assert nc["flag_hot"][HOT] == 1
        assert nc["flag_clutter"][:].sum() < 10
        assert np.isnan(nc["freq_ge_0.1"][5, 3])   # not covered in epoch 0
    assert os.path.exists(os.path.join(sdir, "monthly_summary.csv"))
