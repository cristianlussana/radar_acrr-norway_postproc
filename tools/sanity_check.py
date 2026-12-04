#!/usr/bin/env python3
"""Sanity checks on the MET Norway radar composite archive (ACRR 1h).

Only needs numpy + netCDF4. Three sub-commands:

  env        print Python / package versions available in the current environment
  inventory  scan the archive for a range of years: one CSV row per file
             (product name, grid, time convention, radar nodes, compression),
             plus hourly gaps and duplicates
  inspect    value statistics for one file, per time step (fill values,
             zeros, noise floor, wet fractions, quantisation of small values)
  summary    read inventory CSVs and print periods of constant product name,
             grid and radar node list (candidate "epochs")

Examples
  python3 tools/sanity_check.py env
  python3 tools/sanity_check.py inventory --years 2026 2026 --out /tmp/acrr_sanity
  python3 tools/sanity_check.py inspect /lustre/.../norway.mos...20261204.nc
  python3 tools/sanity_check.py summary --out /tmp/acrr_sanity
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import importlib
import os
import re
import sys
from collections import Counter

import numpy as np

DEFAULT_ROOT = "/lustre/storeB/project/remotesensing/radar/acrr-norway"
VAR = "lwe_precipitation_rate"
EPOCH = dt.datetime(1970, 1, 1)
UNIT_SECONDS = {"second": 1, "seconds": 1, "minute": 60, "minutes": 60,
                "hour": 3600, "hours": 3600, "day": 86400, "days": 86400}
FNAME_RE = re.compile(r"^(?P<product>.+)\.(?P<date>\d{8})\.nc$")

INVENTORY_FIELDS = [
    "file_date", "file", "product", "size_mb", "status", "ntime", "nx", "ny",
    "x0", "x1", "y0", "y1", "t_first", "t_last", "tb_ok", "time_units",
    "has_var", "var_units", "dtype", "fill_value", "zlib", "chunking",
    "nodes", "n_nodes", "missing_nodes", "path",
]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def parse_time_units(units: str) -> tuple[int, int]:
    """Return (seconds per unit, epoch offset in seconds) for CF time units.

    Handles e.g. 'seconds since 1970-01-01 00:00:00 +00:00'.
    """
    m = re.match(
        r"\s*(\w+)\s+since\s+(\d{4})-(\d{1,2})-(\d{1,2})"
        r"(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?\s*"
        r"(?:(Z|UTC|[+-]\d{1,2}(?::?\d{2})?))?\s*$",
        units,
    )
    if not m or m.group(1).lower() not in UNIT_SECONDS:
        raise ValueError(f"cannot parse time units: {units!r}")
    scale = UNIT_SECONDS[m.group(1).lower()]
    y, mo, d = int(m.group(2)), int(m.group(3)), int(m.group(4))
    hh, mi, ss = (int(m.group(i) or 0) for i in (5, 6, 7))
    ref = dt.datetime(y, mo, d, hh, mi, ss)
    offset = int((ref - EPOCH).total_seconds())
    tz = m.group(8)
    if tz and tz not in ("Z", "UTC"):
        sign = -1 if tz.startswith("-") else 1
        digits = tz[1:].replace(":", "")
        tzh = int(digits[:-2] or 0) if len(digits) > 2 else int(digits)
        tzm = int(digits[-2:]) if len(digits) > 2 else 0
        offset -= sign * (tzh * 3600 + tzm * 60)  # local ref -> UTC
    return scale, offset


def to_epoch_seconds(values, units: str) -> np.ndarray:
    scale, offset = parse_time_units(units)
    return np.asarray(values, dtype=np.int64) * scale + offset


def iso(sec) -> str:
    return (EPOCH + dt.timedelta(seconds=int(sec))).strftime("%Y-%m-%dT%H:%M")


def open_nc(path):
    import netCDF4
    return netCDF4.Dataset(path, "r")


# ----------------------------------------------------------------------------
# env
# ----------------------------------------------------------------------------
def cmd_env(args) -> int:
    print(f"python      {sys.version.split()[0]}  ({sys.executable})")
    for name in ["numpy", "netCDF4", "cftime", "scipy", "pandas", "xarray",
                 "dask", "zarr", "numcodecs", "pyproj", "pysteps", "skimage"]:
        try:
            mod = importlib.import_module(name)
            print(f"{name:11s} {getattr(mod, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001
            print(f"{name:11s} NOT AVAILABLE ({type(exc).__name__})")
    try:
        import netCDF4
        print(f"libnetcdf   {netCDF4.__netcdf4libversion__}")
        print(f"libhdf5     {netCDF4.__hdf5libversion__}")
    except Exception:  # noqa: BLE001
        pass
    for var in ("OMP_NUM_THREADS", "PYTHONUNBUFFERED", "VIRTUAL_ENV"):
        print(f"${var}={os.environ.get(var, '')}")
    return 0


# ----------------------------------------------------------------------------
# inventory
# ----------------------------------------------------------------------------
def read_file_meta(path: str):
    """Header-level metadata of one file. Returns (record, epoch seconds or None)."""
    base = os.path.basename(path)
    rec = {"path": path, "file": base, "status": "ok",
           "size_mb": round(os.path.getsize(path) / 1e6, 1)}
    m = FNAME_RE.match(base)
    rec["product"] = m.group("product") if m else "UNPARSED"
    rec["file_date"] = m.group("date") if m else ""
    secs = None
    try:
        with open_nc(path) as nc:
            nc.set_auto_mask(False)
            dims = nc.dimensions
            rec["ntime"] = len(dims["time"]) if "time" in dims else -1
            rec["nx"] = len(dims["Xc"]) if "Xc" in dims else -1
            rec["ny"] = len(dims["Yc"]) if "Yc" in dims else -1
            if "Xc" in nc.variables and rec["nx"] > 0:
                x = nc.variables["Xc"][:]
                rec["x0"], rec["x1"] = int(x[0]), int(x[-1])
            if "Yc" in nc.variables and rec["ny"] > 0:
                y = nc.variables["Yc"][:]
                rec["y0"], rec["y1"] = int(y[0]), int(y[-1])
            if "time" in nc.variables and rec["ntime"] > 0:
                tv = nc.variables["time"]
                units = getattr(tv, "units", "") or ""
                rec["time_units"] = units
                if not units.strip():  # seen in 2023-09-21..29
                    units = "seconds since 1970-01-01 00:00:00"
                    rec["time_units"] = "MISSING (epoch seconds assumed)"
                secs = to_epoch_seconds(tv[:], units)
                rec["t_first"], rec["t_last"] = iso(secs[0]), iso(secs[-1])
                if "time_bnds" in nc.variables:
                    tbv = nc.variables["time_bnds"]
                    tb = to_epoch_seconds(tbv[:], getattr(tbv, "units", "") or units)
                    # expected: [t - 1h, t]
                    ok = np.all(tb[:, 1] == secs) and np.all(tb[:, 0] == secs - 3600)
                    rec["tb_ok"] = "yes" if ok else "NO"
                else:
                    rec["tb_ok"] = "missing"
            v = nc.variables.get(VAR)
            rec["has_var"] = "yes" if v is not None else "NO"
            if v is not None:
                rec["var_units"] = getattr(v, "units", "")
                rec["dtype"] = str(v.dtype)
                rec["fill_value"] = getattr(v, "_FillValue", "")
                filt = v.filters() or {}
                rec["zlib"] = filt.get("zlib", "")
                rec["chunking"] = str(v.chunking()).replace(",", ";")
            mi = nc.variables.get("mosaic_info")
            nodes = getattr(mi, "nodes", "") if mi is not None else ""
            rec["nodes"] = ";".join(sorted(n for n in nodes.split(",") if n))
            rec["n_nodes"] = len([n for n in nodes.split(",") if n])
            miss = getattr(mi, "missing_nodes", "") if mi is not None else ""
            rec["missing_nodes"] = ";".join(sorted(n for n in miss.split(",") if n))
    except Exception as exc:  # noqa: BLE001
        rec["status"] = f"ERROR {type(exc).__name__}: {exc}".replace(",", ";")
    return rec, secs


def cmd_inventory(args) -> int:
    os.makedirs(args.out, exist_ok=True)
    for year in range(args.years[0], args.years[1] + 1):
        inventory_year(args.root, year, args.out, args.max_files)
    return 0


def inventory_year(root: str, year: int, out: str, max_files: int | None) -> None:
    t0 = dt.datetime.now()
    ydir = os.path.join(root, f"{year:04d}")
    files = sorted(glob.glob(os.path.join(ydir, "[0-9][0-9]", "*.nc")))
    other = [f for f in glob.glob(os.path.join(ydir, "**", "*"), recursive=True)
             if os.path.isfile(f) and not f.endswith(".nc")]
    if max_files:
        files = files[:max_files]
    print(f"=== {year}: {len(files)} .nc files in {ydir}/MM/, {len(other)} other files")
    if not files and os.path.isdir(ydir):
        print("    content of year dir:", sorted(os.listdir(ydir))[:20])
    if not files:
        return

    csv_path = os.path.join(out, f"inventory_{year:04d}.csv")
    all_secs = []
    recs = []
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=INVENTORY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for path in files:
            rec, secs = read_file_meta(path)
            w.writerow(rec)
            recs.append(rec)
            if secs is not None:
                all_secs.append(secs)
    os.replace(tmp, csv_path)

    # ---- per-year summary -------------------------------------------------
    c = lambda key: Counter(str(r.get(key, "")) for r in recs)  # noqa: E731
    print(f"    status   : {dict(c('status'))}")
    print(f"    products : {dict(c('product'))}")
    print(f"    ntime    : {dict(sorted(c('ntime').items()))}")
    print(f"    grids    : {dict(Counter((r.get('nx'), r.get('ny'), r.get('x0'), r.get('y0')) for r in recs))}")
    print(f"    tb_ok    : {dict(c('tb_ok'))}")
    print(f"    units    : {dict(c('var_units'))}  dtype {dict(c('dtype'))}  zlib {dict(c('zlib'))}")
    print(f"    n_nodes  : {dict(sorted(c('n_nodes').items()))}")
    nmiss = sum(1 for r in recs if r.get("missing_nodes"))
    print(f"    files with non-empty missing_nodes: {nmiss}")
    sizes = [r["size_mb"] for r in recs]
    print(f"    size MB  : min {min(sizes)} median {np.median(sizes):.1f} max {max(sizes)} total {sum(sizes)/1e3:.1f} GB")

    if all_secs:
        s = np.concatenate(all_secs)
        offhour = int(np.sum(s % 3600 != 0))
        u, cnt = np.unique(s, return_counts=True)
        dups = u[cnt > 1]
        # expected hours: the files of this year hold the hours ending
        # Jan 1 00:00 .. Dec 31 23:00; clipped to the span actually covered
        y_start = int((dt.datetime(year, 1, 1) - EPOCH).total_seconds())
        y_end = int((dt.datetime(year + 1, 1, 1) - EPOCH).total_seconds()) - 3600
        lo, hi = max(y_start, int(u[0])), min(y_end, int(u[-1]))
        expected = np.arange(lo - lo % 3600, hi + 1, 3600)
        missing = np.setdiff1d(expected, u)
        print(f"    hours    : {len(s)} time steps, {len(u)} unique, {len(dups)} duplicated, "
              f"{offhour} not on full hour; span {iso(u[0])} .. {iso(u[-1])}")
        print(f"    missing  : {len(missing)} of {len(expected)} hours in span "
              f"({100*len(missing)/max(len(expected),1):.2f}%)")
        if len(dups):
            print(f"    first duplicates: {[iso(d) for d in dups[:5]]}")
        gaps_path = os.path.join(out, f"gaps_{year:04d}.csv")
        with open(gaps_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["first_missing_end", "last_missing_end", "n_hours"])
            if len(missing):
                breaks = np.where(np.diff(missing) != 3600)[0]
                starts = np.r_[missing[0], missing[breaks + 1]]
                ends = np.r_[missing[breaks], missing[-1]]
                runs = sorted(zip(starts, ends), key=lambda r: r[0] - r[1])
                for a, b in sorted(zip(starts, ends)):
                    w.writerow([iso(a), iso(b), (b - a) // 3600 + 1])
                print("    longest gaps: " + ", ".join(
                    f"{iso(a)}..{iso(b)} ({(b-a)//3600+1}h)" for a, b in runs[:5]))
    print(f"    wrote {csv_path}  ({(dt.datetime.now()-t0).total_seconds():.0f}s)")


# ----------------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------------
def runs_of(rows, key):
    """Consecutive runs of constant value -> list of (value, first_date, last_date, n)."""
    out = []
    for r in rows:
        v = r.get(key, "")
        if out and out[-1][0] == v:
            out[-1][2] = r["file_date"]
            out[-1][3] += 1
        else:
            out.append([v, r["file_date"], r["file_date"], 1])
    return out


def cmd_summary(args) -> int:
    rows = []
    for p in sorted(glob.glob(os.path.join(args.out, "inventory_*.csv"))):
        with open(p, newline="") as fh:
            rows.extend(csv.DictReader(fh))
    rows = [r for r in rows if r["file_date"]]
    rows.sort(key=lambda r: r["file_date"])
    if not rows:
        print("no inventory rows found in", args.out)
        return 1
    print(f"{len(rows)} files, {rows[0]['file_date']} .. {rows[-1]['file_date']}")
    for r in rows:
        r["grid"] = f"{r['nx']}x{r['ny']} x0={r['x0']} y0={r['y0']}"
    for key in ("product", "grid", "var_units", "time_units", "tb_ok", "nodes"):
        runs = runs_of(rows, key)
        print(f"\n--- {key}: {len(runs)} run(s)")
        shown = runs if len(runs) <= args.max_runs else runs[: args.max_runs]
        for v, a, b, n in shown:
            print(f"  {a}..{b} ({n:5d} files)  {v}")
        if len(runs) > args.max_runs:
            print(f"  ... {len(runs) - args.max_runs} more runs")
    # node-set frequencies (useful when the node list flickers day to day)
    print("\n--- node sets by number of files")
    for v, n in Counter(r["nodes"] for r in rows).most_common(args.max_runs):
        dates = [r["file_date"] for r in rows if r["nodes"] == v]
        print(f"  {n:5d} files  {dates[0]}..{dates[-1]}  {v}")
    print("\n--- files with missing_nodes, per year")
    per_year = Counter(r["file_date"][:4] for r in rows if r["missing_nodes"])
    print("  " + ", ".join(f"{y}:{per_year.get(y, 0)}"
                           for y in sorted({r['file_date'][:4] for r in rows})))
    return 0


# ----------------------------------------------------------------------------
# inspect
# ----------------------------------------------------------------------------
BIN_EDGES = np.array([-np.inf, 0.0, 1e-6, 0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, np.inf])
THRESHOLDS = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)


def cmd_inspect(args) -> int:
    with open_nc(args.file) as nc:
        nc.set_auto_mask(False)
        print(f"file: {args.file}")
        print("global attrs:", {k: nc.getncattr(k) for k in nc.ncattrs()})
        v = nc.variables[VAR]
        print(f"{VAR}: dtype {v.dtype} shape {v.shape} chunking {v.chunking()} filters {v.filters()}")
        print("  attrs:", {k: v.getncattr(k) for k in v.ncattrs()})
        fill = getattr(v, "_FillValue", None)
        tv = nc.variables["time"]
        secs = to_epoch_seconds(tv[:], tv.units)
        tb = to_epoch_seconds(nc.variables["time_bnds"][:], tv.units) if "time_bnds" in nc.variables else None
        if "lat" in nc.variables:
            lat, lon = nc.variables["lat"], nc.variables["lon"]
            for name, (j, i) in {"NW": (0, 0), "NE": (0, -1), "SW": (-1, 0), "SE": (-1, -1)}.items():
                print(f"  corner {name}: lat {float(lat[j, i]):.3f} lon {float(lon[j, i]):.3f}")
        mi = nc.variables.get("mosaic_info")
        if mi is not None:
            print("  mosaic_info:", {k: mi.getncattr(k) for k in mi.ncattrs()})

        steps = range(len(secs)) if not args.steps else args.steps
        hist_total = np.zeros(len(BIN_EDGES) - 1, dtype=np.int64)
        mask0 = None
        small_vals = Counter()
        hdr = (f"{'step':>4s} {'time':16s} {'bounds':23s} {'fill%':>6s} {'nan':>6s} {'neg':>6s} "
               f"{'zero%':>6s} " + " ".join(f">={t:<4g}" for t in THRESHOLDS)
               + f" {'mean':>6s} {'p99wet':>7s} {'max':>7s} {'maskdiff':>8s}")
        print("\nper-step statistics (% of covered pixels unless stated)")
        print(hdr)
        for k in steps:
            a = np.asarray(v[k, :, :], dtype=np.float64)
            isfill = np.zeros(a.shape, bool) if fill is None else np.isclose(a, float(fill), rtol=1e-6)
            isnan = np.isnan(a)
            cov = ~(isfill | isnan)
            # round to 1e-4 so float32 values like 0.01 (=0.0099999998) land in the right bin
            vals = np.round(a[cov], 4)
            n = max(vals.size, 1)
            hist_total += np.histogram(vals, bins=BIN_EDGES)[0]
            pos = vals[vals > 0]
            if pos.size:
                small_vals.update(np.round(np.unique(pos)[:10], 6).tolist())
            if mask0 is None:
                mask0 = cov
            maskdiff = int(np.sum(cov != mask0))
            bnd = f"{iso(tb[k,0])[5:]}..{iso(tb[k,1])[11:]}" if tb is not None else "-"
            fr = " ".join(f"{100*np.sum(vals >= t)/n:5.2f}" for t in THRESHOLDS)
            p99 = np.percentile(pos, 99) if pos.size else 0.0
            print(f"{k:4d} {iso(secs[k]):16s} {bnd:23s} {100*isfill.sum()/a.size:6.2f} "
                  f"{int(isnan.sum()):6d} {int(np.sum(vals < 0)):6d} {100*np.sum(vals == 0)/n:6.2f} "
                  f"{fr} {vals.mean() if vals.size else 0:6.3f} {p99:7.2f} "
                  f"{vals.max() if vals.size else 0:7.2f} {maskdiff:8d}")
        print("\nhistogram over all inspected steps (covered pixels):")
        for lo, hi, cnt in zip(BIN_EDGES[:-1], BIN_EDGES[1:], hist_total):
            print(f"  [{lo:>8g}, {hi:<8g}) {cnt:12d}  {100*cnt/max(hist_total.sum(),1):6.2f}%")
        print("\nsmallest positive values seen (value: n steps) -> detection floor / quantisation:")
        print("  ", sorted(small_vals.items())[:15])
    return 0


# ----------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("env", help="print package versions").set_defaults(func=cmd_env)

    pi = sub.add_parser("inventory", help="scan archive, one CSV per year")
    pi.add_argument("--root", default=DEFAULT_ROOT)
    pi.add_argument("--years", nargs=2, type=int, required=True, metavar=("Y0", "Y1"))
    pi.add_argument("--out", required=True, help="output directory for CSVs")
    pi.add_argument("--max-files", type=int, default=None, help="test on the first N files")
    pi.set_defaults(func=cmd_inventory)

    ps = sub.add_parser("summary", help="summarise inventory CSVs")
    ps.add_argument("--out", required=True, help="directory with inventory_YYYY.csv")
    ps.add_argument("--max-runs", type=int, default=40)
    ps.set_defaults(func=cmd_summary)

    pn = sub.add_parser("inspect", help="value statistics of one file")
    pn.add_argument("file")
    pn.add_argument("--steps", nargs="*", type=int, help="time indices (default: all)")
    pn.set_defaults(func=cmd_inspect)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
