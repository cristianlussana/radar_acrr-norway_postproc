#!/usr/bin/env python3
"""Drift check: raw versus percentile-normalised window statistics over the archive.

For every N-th window (default 5) and three latitude bands, the share of valid
pixel-windows above a raw threshold is compared with the mean normalised percentile
(<var>_pct), which is 0.5 by construction for continuous and discrete variables
alike: departures that last much longer than a weather anomaly point to drift.
12-month running means (NaN-aware), network epoch boundaries dashed.

  python3 tools/drift_check.py --png ~/acrr_drift_check.png
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import os

import numpy as np

OUT = "/lustre/storeB/project/metkl/klinogrid/archive/radar_acrr-norway_postproc"
RAW = (("total", 10.0, "total >= 10 mm"), ("max_1h", 5.0, "max_1h >= 5 mm/h"),
       ("n_wet_1", 6, "n_wet_1 >= 6 h"))
BANDS = (("south <62N", -90, 62), ("mid 62-66N", 62, 66), ("north >66N", 66, 90))


def read(nc, name):
    a = np.asarray(nc[name][0])
    if a.dtype == np.uint8:
        b = a.astype(np.float32)
        b[a == 255] = np.nan
        return b
    return a.astype(np.float32)


def rolling(v, n):
    v = np.asarray(v, float)
    n = max(1, min(n, len(v)))
    ok = np.isfinite(v)
    s = np.convolve(np.where(ok, v, 0), np.ones(n), mode="same")
    c = np.convolve(ok.astype(float), np.ones(n), mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c >= n / 2, s / c, np.nan)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=OUT)
    p.add_argument("--step", type=int, default=5, help="use every N-th window")
    p.add_argument("--png", default=os.path.expanduser("~/acrr_drift_check.png"))
    args = p.parse_args(argv)
    import netCDF4
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(glob.glob(f"{args.out}/daily/*/*/acrr_24h_*.nc"))[::args.step]
    lat = None
    series = {}
    for f in files:
        lab = os.path.basename(f).split("_")[-1][:-3]
        g = f"{args.out}/norm/{lab[:4]}/{lab[4:6]}/acrr_24h_norm_{lab}.nc"
        if not os.path.exists(g):
            continue
        t = dt.datetime.strptime(lab, "%Y%m%d%H")
        with netCDF4.Dataset(f) as a, netCDF4.Dataset(g) as b:
            a.set_auto_mask(False); b.set_auto_mask(False)
            if lat is None:
                lat = np.asarray(a["latitude"][:])
            for var, thr, _ in RAW:
                if f"{var}_pct" not in b.variables:
                    continue
                x, pc = read(a, var), read(b, f"{var}_pct")
                ok = np.isfinite(x) & np.isfinite(pc)
                for band, lo, hi in BANDS:
                    m = ok & (lat >= lo) & (lat < hi)
                    n = m.sum()
                    series.setdefault((var, band), []).append(
                        (t, np.mean(x[m] >= thr) if n else np.nan, np.mean(pc[m]) if n else np.nan))
    if not series:
        print("no data")
        return 1
    epochs = []
    ep = os.path.join(args.out, "static", "epochs.csv")
    if os.path.exists(ep):
        with open(ep, newline="") as fh:
            epochs = [r["first_month"] for r in csv.DictReader(fh)][1:]
    n_roll = max(int(round(365 / args.step)), 3)
    fig, ax = plt.subplots(len(RAW), 2, figsize=(15, 3.6 * len(RAW)), sharex=True, squeeze=False)
    for i, (var, thr, label) in enumerate(RAW):
        for band, _, _ in BANDS:
            r = series.get((var, band))
            if not r:
                continue
            d = [x[0] for x in r]
            ax[i, 0].plot(d, rolling([x[1] for x in r], n_roll), label=band)
            ax[i, 1].plot(d, rolling([x[2] for x in r], n_roll), label=band)
        ax[i, 0].set_ylabel(f"share {label}\n(raw)")
        ax[i, 1].set_ylabel(f"mean {var}_pct\n(normalised)")
        ax[i, 1].axhline(0.5, color="k", lw=0.8, ls=":")
    for a in ax.ravel():
        for b in epochs:
            a.axvline(dt.datetime.strptime(b, "%Y%m"), color="0.6", ls="--", lw=0.8)
        a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8); ax[0, 1].legend(fontsize=8)
    fig.suptitle(f"12-month running means (every {args.step}th window); dashed: network epochs")
    fig.tight_layout()
    fig.savefig(args.png, dpi=85)
    print("wrote", args.png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
