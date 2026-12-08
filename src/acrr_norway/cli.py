"""Command line: python -m acrr_norway <command> ...

  hours  --start 2026-12-03T06 --end 2026-12-04T06
         list the hours of a window: file, index, format, coverage, wet fraction,
         radar list; reports missing hours (quick check of the reader)
  scan   --month 2022-01
         monthly per-pixel scan (see acrr_norway.scan)
  static analysis of all monthly scans: network epochs, radar footprints,
         static quality maps (see acrr_norway.static)
  daily  --start 2026-12-03T06 --end 2026-12-04T06      one window, or
         --month 2026-11 [--end-hour 6] [--hours 24]   all windows ending in a month
         window statistics with QC (see acrr_norway.daily)
  steps  calibration steps per radar from the monthly scans (see acrr_norway.steps)
  norm-hist --year 2022           step 1 of the percentile normalisation
  norm --month 2022-01 [--exclude-years 2020,2023]   step 2 (see acrr_norway.norm)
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


def cmd_daily(args) -> int:
    import os
    from . import daily
    if args.month:
        y, m = (int(x) for x in args.month.split("-"))
        windows = daily.month_windows(y, m, args.end_hour, args.hours)
    elif args.start and args.end:
        windows = [(io.parse_date(args.start), io.parse_date(args.end))]
    else:
        print("give --month or --start and --end")
        return 2
    static_dir = None if args.no_static else (args.static or os.path.join(args.out, "static"))
    return daily.run_windows(windows, args.root, args.out, static_dir,
                             overwrite=args.overwrite, harmonize=not args.raw)


def _years(text):
    return {int(y) for y in text.replace(" ", "").split(",") if y} if text else set()


def cmd_steps(args) -> int:
    from . import steps
    return steps.run(args.out)


def cmd_norm_hist(args) -> int:
    from . import norm
    return norm.build_hist(args.year, args.out, args.hours, args.overwrite)


def cmd_norm(args) -> int:
    from . import norm
    y, m = (int(x) for x in args.month.split("-"))
    return norm.normalise_month(y, m, args.out, _years(args.exclude_years), args.hours, args.overwrite)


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

    pd = sub.add_parser("daily", help="window statistics with QC")
    pd.add_argument("--start", help="%%Y-%%m-%%dT%%H (UTC)")
    pd.add_argument("--end", help="%%Y-%%m-%%dT%%H (UTC)")
    pd.add_argument("--month", help="YYYY-MM: all windows ending in this month")
    pd.add_argument("--end-hour", type=int, default=6, help="window end hour (UTC), default 6")
    pd.add_argument("--hours", type=int, default=24, help="window length, default 24")
    pd.add_argument("--out", default=DEFAULT_OUT)
    pd.add_argument("--static", help="static dir (default OUT/static)")
    pd.add_argument("--no-static", action="store_true", help="no static/outage QC")
    pd.add_argument("--overwrite", action="store_true")
    pd.add_argument("--raw", action="store_true", help="do not harmonize old format")
    pd.set_defaults(func=cmd_daily)

    pst = sub.add_parser("steps", help="calibration steps per radar from the scans")
    pst.add_argument("--out", default=DEFAULT_OUT)
    pst.set_defaults(func=cmd_steps)

    pn = sub.add_parser("norm-hist", help="yearly block histograms of window totals")
    pn.add_argument("--year", type=int, required=True)
    pn.add_argument("--hours", type=int, default=24)
    pn.add_argument("--out", default=DEFAULT_OUT)
    pn.add_argument("--overwrite", action="store_true")
    pn.set_defaults(func=cmd_norm_hist)

    pm = sub.add_parser("norm", help="percentile-normalised totals for one month")
    pm.add_argument("--month", required=True, help="YYYY-MM")
    pm.add_argument("--exclude-years", default=None,
                    help="comma-separated test/validation years kept out of all references")
    pm.add_argument("--hours", type=int, default=24)
    pm.add_argument("--out", default=DEFAULT_OUT)
    pm.add_argument("--overwrite", action="store_true")
    pm.set_defaults(func=cmd_norm)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
