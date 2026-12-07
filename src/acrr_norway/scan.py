"""Monthly per-pixel scan of the archive (pass 1).

For one calendar month (hours ending 01:00 of day 1 .. 00:00 of the next month) it
accumulates, per pixel:

  n_valid           hours with coverage
  n_ge(threshold)   hours with value >= threshold (mm/h)
  total             sum over valid hours (mm)
  max_1h            maximum hourly value
  n_top             hours at the saturation level (47.62 mm/h)
  node_absent_wet   per radar: hours with value >= 0.1 while that radar is NOT in
                    the file's node list (footprint / outage analysis);
  node_absent_valid per radar: hours with coverage while that radar is absent
                    (separates "area becomes no-data" from "area becomes 0 mm");
                    node_absent_hours gives the number of such hours

and writes one row per hour to a CSV (domain wet fractions, mean, max, saturated
pixels, radar lists, format, off-grid fraction).  Hours failing the frame
saturation test (qc.frame_saturation_bad) are written to the CSV with rejected=1
and are NOT accumulated.

Outputs:  OUT/scan/YYYY/acrr_scan_YYYYMM.nc  and  acrr_scan_hourly_YYYYMM.csv
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import resource
import time

import numpy as np

from . import io, qc

THRESHOLDS = (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0)
TOP = io.LEVEL_MAX * (1 - 1e-4)
HOURLY_FIELDS = ["end", "file_day", "index", "fmt", "time_units_assumed", "n_cov",
                 "wet_0.1", "wet_0.5", "wet_1", "wet_5", "mean", "max", "n_top",
                 "raw_offgrid", "n_nodes", "absent_nodes", "missing_nodes", "rejected"]


def month_bounds(year: int, month: int) -> tuple[dt.datetime, dt.datetime]:
    start = dt.datetime(year, month, 1)
    end = dt.datetime(year + (month == 12), month % 12 + 1, 1)
    return start, end


def out_paths(out: str, year: int, month: int) -> tuple[str, str]:
    d = os.path.join(out, "scan", f"{year:04d}")
    return (os.path.join(d, f"acrr_scan_{year:04d}{month:02d}.nc"),
            os.path.join(d, f"acrr_scan_hourly_{year:04d}{month:02d}.csv"))


def log(msg: str) -> None:
    print(f"{dt.datetime.now(dt.timezone.utc):%H:%M:%S} {msg}", flush=True)


def scan_month(year: int, month: int, root: str, out: str, overwrite: bool = False,
               harmonize: bool = True) -> int:
    nc_path, csv_path = out_paths(out, year, month)
    if os.path.exists(nc_path) and not overwrite:
        log(f"exists, skipping: {nc_path}")
        return 0
    os.makedirs(os.path.dirname(nc_path), exist_ok=True)
    start, end = month_bounds(year, month)
    expected = io.hours_in_window(start, end)
    t0 = time.time()
    log(f"scan {year}-{month:02d}: {len(expected)} expected hours, root {root}")

    acc = None
    nodes = io.KNOWN_NODES
    node_hours = np.zeros(len(nodes), np.int32)
    first_path = None
    formats, read_ends, n_rejected = {}, [], 0
    tmp_csv = csv_path + ".tmp"
    with open(tmp_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HOURLY_FIELDS)
        w.writeheader()
        for h in io.iter_hours(start, end, root=root, harmonize=harmonize, log=log):
            a = h.data
            cov = ~np.isnan(a)
            fst = qc.frame_stats(a)
            rejected = qc.frame_saturation_bad(fst)
            if rejected:
                n_rejected += 1
                log(f"REJECTED frame {io.iso(h.end)}: {fst['n_top']} saturated of {fst['n_wet']} wet px")
                w.writerow({"end": io.iso(h.end), "file_day": f"{h.info.day:%Y%m%d}",
                            "index": h.index, "fmt": h.info.fmt, "n_cov": fst["n_cov"],
                            "wet_0.1": f"{fst['wet_frac']:.5f}", "mean": f"{fst['mean']:.5f}",
                            "n_top": fst["n_top"], "rejected": 1})
                read_ends.append(h.end)
                continue
            if acc is None:
                shape = a.shape
                first_path = h.info.path
                acc = {
                    "n_valid": np.zeros(shape, np.uint16),
                    "n_ge": np.zeros((len(THRESHOLDS),) + shape, np.uint16),
                    "total": np.zeros(shape, np.float64),
                    "max_1h": np.full(shape, np.nan, np.float32),
                    "n_top": np.zeros(shape, np.uint16),
                    "node_absent_wet": np.zeros((len(nodes),) + shape, np.uint16),
                    "node_absent_valid": np.zeros((len(nodes),) + shape, np.uint16),
                }
            acc["n_valid"] += cov
            with np.errstate(invalid="ignore"):
                for i, thr in enumerate(THRESHOLDS):
                    acc["n_ge"][i] += a >= thr * (1 - 1e-4)
                top = a >= TOP
                acc["n_top"] += top
                wet = a >= THRESHOLDS[0] * (1 - 1e-4)
            acc["total"] += np.where(cov, a, 0.0)
            np.fmax(acc["max_1h"], a, out=acc["max_1h"])

            absent = ()
            if h.info.nodes:  # only files with a radar list
                absent = tuple(n for n in nodes if n not in h.info.nodes)
                for n in absent:
                    j = nodes.index(n)
                    node_hours[j] += 1
                    acc["node_absent_wet"][j] += wet
                    acc["node_absent_valid"][j] += cov
                unknown = set(h.info.nodes) - set(nodes)
                if unknown:
                    log(f"WARNING unknown radar node(s) {sorted(unknown)} in {h.info.path}")

            vals = a[cov]
            ncov = max(vals.size, 1)
            w.writerow({
                "end": io.iso(h.end), "file_day": f"{h.info.day:%Y%m%d}", "index": h.index,
                "fmt": h.info.fmt, "time_units_assumed": int(h.info.time_units_assumed),
                "n_cov": vals.size,
                "wet_0.1": f"{np.sum(vals >= 0.1 * (1 - 1e-4)) / ncov:.5f}",
                "wet_0.5": f"{np.sum(vals >= 0.5 * (1 - 1e-4)) / ncov:.5f}",
                "wet_1": f"{np.sum(vals >= 1.0 * (1 - 1e-4)) / ncov:.5f}",
                "wet_5": f"{np.sum(vals >= 5.0 * (1 - 1e-4)) / ncov:.5f}",
                "mean": f"{vals.mean() if vals.size else np.nan:.5f}",
                "max": f"{vals.max() if vals.size else np.nan:.3f}",
                "n_top": int(np.sum(top)),
                "raw_offgrid": f"{h.raw_offgrid:.4f}",
                "n_nodes": len(h.info.nodes),
                "absent_nodes": ";".join(absent),
                "missing_nodes": ";".join(h.info.missing_nodes),
                "rejected": 0,
            })
            formats[h.info.fmt] = formats.get(h.info.fmt, 0) + 1
            read_ends.append(h.end)

    n_read = len(read_ends)
    missing = np.setdiff1d(expected, np.asarray(read_ends, np.int64))
    log(f"read {n_read} of {len(expected)} hours, formats {formats}, "
        f"{len(missing)} missing, {n_rejected} rejected frames")
    if acc is None:
        os.remove(tmp_csv)
        log("no data for this month, nothing written")
        return 0

    write_scan_nc(nc_path, acc, node_hours, nodes, first_path, year, month,
                  expected, n_read - n_rejected, missing, formats, harmonize, n_rejected)
    os.replace(tmp_csv, csv_path)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    log(f"wrote {nc_path} ({os.path.getsize(nc_path)/1e6:.1f} MB) "
        f"in {time.time()-t0:.0f}s, peak memory {peak:.0f} MB")
    return 0


def write_scan_nc(path, acc, node_hours, nodes, grid_from, year, month, expected,
                  n_read, missing, formats, harmonize, n_rejected=0):
    import netCDF4
    grid = io.read_grid(grid_from)
    ny, nx = acc["n_valid"].shape
    tmp = path + ".tmp"
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as nc:
        nc.createDimension("Yc", ny)
        nc.createDimension("Xc", nx)
        nc.createDimension("threshold", len(THRESHOLDS))
        nc.createDimension("node", len(nodes))
        nc.createDimension("nchar", 8)
        kw = dict(zlib=True, complevel=4, shuffle=True)

        x = nc.createVariable("Xc", "f4", ("Xc",))
        x[:] = grid["Xc"]
        x.setncatts({"axis": "X", "standard_name": "projection_x_coordinate", "units": "m"})
        y = nc.createVariable("Yc", "f4", ("Yc",))
        y[:] = grid["Yc"]
        y.setncatts({"axis": "Y", "standard_name": "projection_y_coordinate", "units": "m"})
        p = nc.createVariable("projection_utm", "i4")
        if grid["projection"]:
            p.setncatts(grid["projection"])
        th = nc.createVariable("threshold", "f4", ("threshold",))
        th[:] = THRESHOLDS
        th.units = "mm/h"
        nd = nc.createVariable("node", "S1", ("node", "nchar"))
        nd[:] = netCDF4.stringtochar(np.array(nodes, dtype="S8"))
        nh = nc.createVariable("node_absent_hours", "i4", ("node",))
        nh[:] = node_hours
        nh.long_name = "hours in which the radar is not in the file's node list"

        def var(name, dtype, dims, data, **attrs):
            v = nc.createVariable(name, dtype, dims, **kw,
                                  fill_value=np.float32(np.nan) if dtype == "f4" else None)
            v[:] = data
            if "Yc" in dims:
                v.grid_mapping = "projection_utm"
            v.setncatts(attrs)

        nv = acc["n_valid"]
        var("n_valid", "u2", ("Yc", "Xc"), nv, long_name="hours with radar coverage")
        var("n_ge", "u2", ("threshold", "Yc", "Xc"), acc["n_ge"],
            long_name="hours with value >= threshold")
        tot = np.where(nv > 0, acc["total"], np.nan).astype(np.float32)
        var("total", "f4", ("Yc", "Xc"), tot, units="mm",
            long_name="sum over valid hours (not rescaled for missing hours)")
        var("max_1h", "f4", ("Yc", "Xc"), acc["max_1h"], units="mm/h",
            long_name="maximum hourly value")
        var("n_top", "u2", ("Yc", "Xc"), acc["n_top"],
            long_name=f"hours at the saturation level ({io.LEVEL_MAX:.2f} mm/h)")
        var("node_absent_wet", "u2", ("node", "Yc", "Xc"), acc["node_absent_wet"],
            long_name="hours with value >= 0.1 mm/h while the radar is not in the node list")
        var("node_absent_valid", "u2", ("node", "Yc", "Xc"), acc["node_absent_valid"],
            long_name="hours with coverage while the radar is not in the node list")

        nc.setncatts({
            "title": "Monthly per-pixel scan of the radar ACRR-1h composite",
            "source_product": io.PRODUCT,
            "year": year, "month": month,
            "n_hours_expected": len(expected),
            "n_hours_read": n_read,
            "n_hours_missing": len(missing),
            "n_hours_rejected": n_rejected,
            "complete": int(len(missing) == 0),
            "formats": ";".join(f"{k}:{v}" for k, v in sorted(formats.items())),
            "harmonized_to_8bit_levels": int(harmonize),
            "level_min": io.LEVEL_MIN, "level_ratio": io.LEVEL_RATIO,
            "level_max": io.LEVEL_MAX,
            "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} acrr_norway scan",
            "Conventions": "CF-1.8",
        })
    os.replace(tmp, path)
