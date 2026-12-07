"""Small synthetic files in the archive format, for tests."""
from __future__ import annotations

import datetime as dt
import os

import netCDF4
import numpy as np

from acrr_norway import io

NY, NX = 18, 15


def make_day(root, day: dt.date, fmt="new", nodes="nober,nosmn,noand", missing_nodes="",
             skip_steps=(), time_units="seconds since 1970-01-01 00:00:00 +00:00",
             product=io.PRODUCT, seed=0, value=None, ny=NY, nx=NX, nocov=None,
             modify=None):
    rng = np.random.default_rng(seed + day.toordinal())
    d = os.path.join(root, f"{day:%Y}", f"{day:%m}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{product}.{day:%Y%m%d}.nc")
    e0 = io.to_sec(dt.datetime(day.year, day.month, day.day))
    ends = np.array([e0 + k * 3600 for k in range(24) if k not in skip_steps])
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("nv", 2)
        nc.createDimension("Xc", nx)
        nc.createDimension("Yc", ny)
        t = nc.createVariable("time", "i4", ("time",))
        if time_units:
            t.units = time_units
        tb = nc.createVariable("time_bnds", "i4", ("time", "nv"))
        if time_units:
            tb.units = time_units
        x = nc.createVariable("Xc", "f4", ("Xc",))
        x[:] = np.arange(nx) * 1000 - 295000
        y = nc.createVariable("Yc", "f4", ("Yc",))
        y[:] = 8124000 - np.arange(ny) * 1000
        p = nc.createVariable("projection_utm", "i4")
        p.grid_mapping_name = "transverse_mercator"
        if fmt == "new":
            mi = nc.createVariable("mosaic_info", "i4")
            mi.nodes = nodes
            mi.missing_nodes = missing_nodes
        v = nc.createVariable(io.VAR, "f4", ("time", "Yc", "Xc"),
                              fill_value=np.float32(9.96921e36), zlib=True)
        v.units = "mm/h" if fmt == "new" else "mm"
        n = len(ends)
        t[:] = ends
        tb[:, 0] = ends - 3600
        tb[:, 1] = ends
        if value is not None:
            a = np.full((n, ny, nx), value, np.float32)
        else:
            a = np.where(rng.random((n, ny, nx)) < 0.3,
                         rng.gamma(0.6, 1.2, (n, ny, nx)), 0).astype(np.float32)
        if modify is not None:
            a = modify(a)
        if fmt == "new":
            a = io.to_levels(a)
        else:
            a = np.round(a, 4)
        if nocov is None:
            mask = np.zeros((ny, nx), bool)
            mask[:4, :5] = True        # no coverage corner
        else:
            mask = nocov
        a[:, mask] = 9.96921e36
        v[:] = a
    return path
