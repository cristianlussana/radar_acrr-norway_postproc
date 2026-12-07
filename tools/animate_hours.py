#!/usr/bin/env python3
"""Animated GIF of the hourly radar fields of a period and area, with the
anomalous-propagation clutter indices (qc.clutter_indices) next to it.

Panels: hourly value (mm/h, log scale) | texture T | stationarity S.
Pixel-hours classified as anaprop-like (S >= qc.ANAPROP_S and T >= qc.ANAPROP_T)
are outlined in red on the first panel.

Example (sea clutter off the south-west coast, 1 Jul 2018):
  python3 tools/animate_hours.py --start 2018-06-30T06 --end 2018-07-01T06 \
      --lat 59.5 --lon 4.0 --size 250 --out ~/anaprop_20180701.gif
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from acrr_norway import io, qc, radars  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="%%Y-%%m-%%dT%%H (UTC)")
    p.add_argument("--end", required=True, help="%%Y-%%m-%%dT%%H (UTC)")
    p.add_argument("--lat", type=float, required=True, help="centre latitude")
    p.add_argument("--lon", type=float, required=True, help="centre longitude")
    p.add_argument("--size", type=int, default=250, help="box size in km (default 250)")
    p.add_argument("--root", default=io.DEFAULT_ROOT)
    p.add_argument("--out", required=True, help="output .gif")
    p.add_argument("--fps", type=float, default=2.0)
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter
    from matplotlib.colors import LogNorm
    from pyproj import Transformer

    start, end = io.parse_date(args.start), io.parse_date(args.end)
    hours = list(io.iter_hours(start - dt.timedelta(hours=1), end, root=args.root, log=print))
    if not hours:
        print("no data")
        return 1
    g = io.read_grid(hours[0].info.path)
    proj4 = g["projection"].get("proj4", radars.UTM33) if g["projection"] else radars.UTM33
    x0, y0 = Transformer.from_crs("EPSG:4326", proj4, always_xy=True).transform(args.lon, args.lat)
    i0 = int(np.argmin(np.abs(g["Xc"] - x0)))
    j0 = int(np.argmin(np.abs(g["Yc"] - y0)))
    h, m = args.size // 2, 20                      # half size, margin for the filters
    ny, nx = hours[0].data.shape
    js, je = max(j0 - h - m, 0), min(j0 + h + m, ny)
    is_, ie = max(i0 - h - m, 0), min(i0 + h + m, nx)
    inner = (slice(j0 - h - js, j0 + h - js), slice(i0 - h - is_, i0 + h - is_))
    sites = radars.site_xy(proj4)

    fig, ax = plt.subplots(1, 3, figsize=(15, 5.6))
    writer = PillowWriter(fps=args.fps)
    prev_end, prev_a = None, None
    t_start = io.to_sec(start)
    with writer.saving(fig, os.path.expanduser(args.out), dpi=70):
        for hr in hours:
            a = hr.data[js:je, is_:ie]
            T, S = qc.clutter_indices(a, prev_a if prev_end == hr.end - io.HOUR else None)
            prev_end, prev_a = hr.end, a
            if hr.end <= t_start:
                continue
            ana = qc.anaprop_like(T, S) & (a >= qc.WET)
            for k in ax:
                k.clear()
            ax[0].imshow(np.where(a[inner] > 0, a[inner], np.nan), norm=LogNorm(0.1, 20), cmap="viridis",
                         interpolation="nearest")
            if ana[inner].any():
                ax[0].contour(ana[inner].astype(float), levels=[0.5], colors="red", linewidths=0.6)
            ax[0].set_title(f"{io.iso(hr.end)} mm/h   ({int(ana[inner].sum())} px anaprop-like)")
            ax[1].imshow(T[inner], vmin=0, vmax=0.8, cmap="magma", interpolation="nearest")
            ax[1].set_title(f"texture T (anaprop >= {qc.ANAPROP_T})")
            ax[2].imshow(S[inner], vmin=-0.2, vmax=1.0, cmap="RdBu_r", interpolation="nearest")
            ax[2].set_title(f"stationarity S (anaprop >= {qc.ANAPROP_S})")
            for code, (sx, sy) in sites.items():       # radar sites inside the box
                ii = np.argmin(np.abs(g["Xc"] - sx)) - (i0 - h)
                jj = np.argmin(np.abs(g["Yc"] - sy)) - (j0 - h)
                if 0 <= ii < 2 * h and 0 <= jj < 2 * h:
                    for k in ax:
                        k.plot(ii, jj, "w^", ms=7, mec="k")
                    ax[0].annotate(code, (ii, jj), color="w", fontsize=8)
            for k in ax:
                k.set_xticks([]); k.set_yticks([])
            fig.tight_layout()
            writer.grab_frame()
    plt.close(fig)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
