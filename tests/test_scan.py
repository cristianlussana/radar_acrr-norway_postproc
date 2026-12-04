import datetime as dt
import os

import netCDF4
import numpy as np

from acrr_norway import io, scan
from synth import make_day


def test_scan_month(tmp_path):
    root, out = str(tmp_path / "root"), str(tmp_path / "out")
    make_day(root, dt.date(2022, 1, 14), nodes="noand,nober,nosmn")
    make_day(root, dt.date(2022, 1, 15), nodes="nober,nosmn", missing_nodes="noand")
    make_day(root, dt.date(2022, 1, 16), fmt="old")   # old file inside the new era
    scan.scan_month(2022, 1, root, out)
    nc_path, csv_path = scan.out_paths(out, 2022, 1)
    assert os.path.exists(nc_path) and os.path.exists(csv_path)
    with netCDF4.Dataset(nc_path) as nc:
        nc.set_auto_mask(False)
        nv = nc["n_valid"][:]
        # 14th: hours 01..23 (00 belongs to Jan 2022? yes: hour ending 14T00 is in 14th file)
        assert nv.max() == 72 and nv[0, 0] == 0
        assert nc.n_hours_expected == 31 * 24 and nc.n_hours_read == 72
        assert nc.complete == 0
        nodes = [n for n in netCDF4.chartostring(nc["node"][:])]
        j = nodes.index("noand")
        assert nc["node_absent_hours"][j] == 24          # only the 15th has a list without noand
        assert nc["node_absent_hours"][nodes.index("nohgb")] == 48
        ge = nc["n_ge"][:]
        assert (ge[0] >= ge[1]).all() and (ge[0] <= nv).all()
        tot = nc["total"][:]
        assert np.isnan(tot[0, 0]) and np.nanmax(tot) > 0
    # second call skips
    scan.scan_month(2022, 1, root, out)
