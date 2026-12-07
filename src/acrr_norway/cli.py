"""Command line: python -m acrr_norway <command> ...

  hours  --start 2026-12-03T06 --end 2026-12-04T06
         list the hours of a window: file, index, format, coverage, wet fraction,
         radar list; reports missing hours (quick check of the reader)
  scan   --month 2022-01
         monthly per-pixel scan (see acrr_norway.scan)
  static analysis of all monthly scans: coverage epochs, radar footprints,
         clutter/blockage/hot-pixel maps (see acrr_norway.static)
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from . import io

DEFAULT_OUT = "/lustre/storeB/project/metkl/klinogrid/archive/radar_acrr-norway_postproc"


def cmd_hours(args) -> int:
    start, end = io.parse_date(args.start), io.parse_date(args.end)
    expected = io.hours_in_window(start, end)
    got = []
    print(f"window {start:%Y-%m-%dT%H} .. {end:%Y-%m-%dT%H}: {len(expected)} hours expected")
    print(f"{'end':13s} {'file':8s} {'k':>2s} {'fmt':4s} {'offgrid':>7s} {'cov':>8s} "
          f"{'wet%':>6s} {'mean':>6s} {'max':>6s}  absent radars / missing_nodes")
    for h in io.iter_hours(start, end, root=args.root, harmonize=not args.raw):
        a = h.data
        v = a[~np.isnan(a)]
        absent = [n for n in io.KNOWN_NODES if n not in h.info.nodes] if h.info.nodes else ["(no list)"]
        print(f"{io.iso(h.end):13s} {h.info.day:%Y%m%d} {h.index:2d} {h.info.fmt:4s} "
              f"{h.raw_offgrid:7.4f} {v.size:8d} {100*np.mean(v >= 0.0999):6.2f} "
              f"{v.mean():6.3f} {v.max():6.2f}  {','.join(absent)} / {','.join(h.info.missing_nodes)}")
        got.append(h.end)
    missing = np.setdiff1d(expected, np.asarray(got, np.int64))
    print(f"read {len(got)} hours, missing {len(missing)}: {[io.iso(m) for m in missing][:24]}")
    return 0


def cmd_scan(args) -> int:
    from .scan import scan_month
    year, month = (int(x) for x in args.month.split("-"))
    return scan_month(year, month, root=args.root, out=args.out,
                      overwrite=args.overwrite, harmonize=not args.raw)


def cmd_static(args) -> int:
    from .static import analyze
    return analyze(args.out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="acrr_norway", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=io.DEFAULT_ROOT, help="radar archive root")
    sub = p.add_subparsers(dest="cmd", required=True)

    ph = sub.add_parser("hours", help="list hours of a window")
    ph.add_argument("--start", required=True, help="%%Y-%%m-%%dT%%H (UTC)")
    ph.add_argument("--end", required=True, help="%%Y-%%m-%%dT%%H (UTC)")
    ph.add_argument("--raw", action="store_true", help="do not harmonize old format")
    ph.set_defaults(func=cmd_hours)

    ps = sub.add_parser("scan", help="monthly per-pixel scan")
    ps.add_argument("--month", required=True, help="YYYY-MM")
    ps.add_argument("--out", default=DEFAULT_OUT)
    ps.add_argument("--overwrite", action="store_true")
    ps.add_argument("--raw", action="store_true", help="do not harmonize old format")
    ps.set_defaults(func=cmd_scan)

    pa = sub.add_parser("static", help="epochs, footprints and static maps from the scans")
    pa.add_argument("--out", default=DEFAULT_OUT)
    pa.set_defaults(func=cmd_static)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
