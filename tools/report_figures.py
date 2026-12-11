#!/usr/bin/env python3
"""Figures for the report, from the outputs of the chain (OUT).

  qmaps   --epoch 5 [--radar noand] [--zoom LAT LON SIZE_KM]
                                         quality maps of one network epoch:
                                         azimuthal ratio, flags, footprint of a radar
  summary                                re-plot static/monthly_summary.png from its CSV
  anaprop --case 2018-06-30 59.5 4.0 --case 2023-08-07 61.0 10.0 [--size 250]
                                         one row per case: hourly field, texture T,
                                         stationarity S, field without anaprop-like
                                         pixels; a date (YYYY-MM-DD) picks the hour with
                                         the most anaprop-like pixels in the box (or the
                                         wettest hour if there are none)
  window  --end 2023-08-08T06            final products of one window: total, max_1h,
                                         n_wet_1, n_valid, total_pct, total_z
  compare --end 2023-02-10T06 --lat 58.65 --lon 6.88 [--size 120]
                                         window total without QC (sum of the hourly
                                         fields) versus the total after QC
  qcstats [--step 3]                     data removed by each QC step, per year
                                         (also writes a CSV next to the PNG)
  clim    [--step 1]                     mean annual total (final product 1) and yearly
                                         mean / spread of total_z (final product 2)

Every command writes one figure: --png FILE (PNG or PDF, from the extension).
qcstats and clim read many files (about 10-30 min for the whole archive); run them
with jobs/report_figures.sh, e.g.  CMD="clim" qsub -v CMD jobs/report_figures.sh

Examples
  python3 tools/report_figures.py qmaps --epoch 5 --radar noand --png ~/fig_qmaps.png
  python3 tools/report_figures.py window --end 2023-08-08T06 --png ~/fig_window.png
  python3 tools/report_figures.py compare --end 2023-02-10T06 --lat 58.65 --lon 6.88 --png ~/fig_windfarm.png
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from acrr_norway import io, radars  # noqa: E402

OUT = "/lustre/storeB/project/metkl/klinogrid/archive/radar_acrr-norway_postproc"
MASK_BITS = 1 | 8 | 16 | 32          # clutter, hot pixel, noisy sector, strong (set to missing)
FLAGS = ((1, "clutter", "#d62728"), (32, "strong", "#9467bd"), (8, "hot pixel", "#000000"),
         (16, "noisy sector", "#ff7f0e"), (2, "spoke (kept)", "#1f77b4"),
         (4, "blockage (kept)", "#8c8c00"))


# ---------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------
def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})
    return plt


def read2d(nc, name):
    """First time step of a variable as float32, fill values as NaN."""
    v = nc[name]
    a = np.asarray(v[0] if v.ndim == 3 else v[:])
    if np.issubdtype(a.dtype, np.integer):
        b = a.astype(np.float32)
        fill = getattr(v, "_FillValue", None)
        if fill is not None:
            b[a == fill] = np.nan
        return b
    return a.astype(np.float32)


def grid_of(nc):
    xc = np.asarray(nc["Xc"][:], np.float64) / 1000.0
    yc = np.asarray(nc["Yc"][:], np.float64) / 1000.0
    return xc, yc


def bbox(valid: np.ndarray, margin: int = 10):
    rows = np.nonzero(valid.any(axis=1))[0]
    cols = np.nonzero(valid.any(axis=0))[0]
    if rows.size == 0:
        return slice(None), slice(None)
    return (slice(max(rows[0] - margin, 0), rows[-1] + margin + 1),
            slice(max(cols[0] - margin, 0), cols[-1] + margin + 1))


def show(ax, a, xc, yc, sl, **kw):
    """imshow of a[sl] with km extent, north up."""
    a, x, y = a[sl], xc[sl[1]], yc[sl[0]]
    dx = abs(x[1] - x[0]) if x.size > 1 else 1.0
    ext = (x.min() - dx / 2, x.max() + dx / 2, y.min() - dx / 2, y.max() + dx / 2)
    origin = "upper" if y[0] > y[-1] else "lower"
    im = ax.imshow(a, extent=ext, origin=origin, interpolation="nearest", **kw)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    return im


def background(ax, covered, xc, yc, sl):
    from matplotlib.colors import ListedColormap
    show(ax, np.where(covered, 1.0, 0.0), xc, yc, sl, cmap=ListedColormap(["#f4f4f4", "#dcdcdc"]),
         vmin=0, vmax=1)


def sites(ax, proj4=radars.UTM33, codes=None):
    xl, yl = ax.get_xlim(), ax.get_ylim()
    for c, (x, y) in radars.site_xy(proj4).items():
        if (codes is None or c in codes) and min(xl) <= x / 1000 <= max(xl) and min(yl) <= y / 1000 <= max(yl):
            ax.plot(x / 1000.0, y / 1000.0, "o", ms=2.5, mfc="white", mec="k", mew=0.5)
    ax.set_xlim(xl); ax.set_ylim(yl)


def log_ticks(cb, ticks):
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t:g}" for t in ticks])
    cb.ax.minorticks_off()


def save(fig, path):
    path = os.path.expanduser(path)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("wrote", path)


def ordinal(n: int) -> str:
    return f"{n}" + ("th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


def full_years(counts: dict) -> list:
    """Years with at least a quarter of the median number of windows (drops e.g. the
    single window of 2009 that ends on 2010-01-01)."""
    if not counts:
        return []
    med = float(np.median(list(counts.values())))
    return sorted(y for y, c in counts.items() if c >= 0.25 * med)


def positive(v):
    """Zeros as NaN, so that they are not drawn on a log axis."""
    v = np.asarray(v, float)
    return np.where(v > 0, v, np.nan)


def zoom_slices(xc, yc, lat, lon, size_km):
    """Row/column slices of a box of size_km around (lat, lon)."""
    from pyproj import Transformer
    x0, y0 = Transformer.from_crs("EPSG:4326", radars.UTM33, always_xy=True).transform(lon, lat)
    i0 = int(np.argmin(np.abs(xc - x0 / 1000))); j0 = int(np.argmin(np.abs(yc - y0 / 1000)))
    h = int(size_km) // 2
    return slice(max(j0 - h, 0), j0 + h), slice(max(i0 - h, 0), i0 + h)


def _anaprop_hour(t_end, lat, lon, size, root):
    """Field, T, S and anaprop mask of the hour ending t_end in a box (km)."""
    from pyproj import Transformer
    from acrr_norway import qc
    hrs = list(io.iter_hours(t_end - dt.timedelta(hours=2), t_end, root=root, log=None))
    if not hrs or hrs[-1].end != io.to_sec(t_end):
        return None
    g = io.read_grid(hrs[-1].info.path)
    xc = np.asarray(g["Xc"], float) / 1000.0
    yc = np.asarray(g["Yc"], float) / 1000.0
    x0, y0 = Transformer.from_crs("EPSG:4326", radars.UTM33, always_xy=True).transform(lon, lat)
    i0 = int(np.argmin(np.abs(xc - x0 / 1000))); j0 = int(np.argmin(np.abs(yc - y0 / 1000)))
    h, m = size // 2, 20                           # half size, margin for the filters
    ny, nx = hrs[-1].data.shape
    js, je = max(j0 - h - m, 0), min(j0 + h + m, ny)
    is_, ie = max(i0 - h - m, 0), min(i0 + h + m, nx)
    a = hrs[-1].data[js:je, is_:ie]
    prev = hrs[-2].data[js:je, is_:ie] if len(hrs) > 1 and hrs[-2].end == hrs[-1].end - io.HOUR else None
    T, S = qc.clutter_indices(a, prev)
    ana = qc.anaprop_like(T, S) & (a >= qc.WET)
    inner = (slice(j0 - h - js, j0 + h - js), slice(i0 - h - is_, i0 + h - is_))
    sl = (slice(js + inner[0].start, js + inner[0].stop), slice(is_ + inner[1].start, is_ + inner[1].stop))
    return dict(a=a[inner], T=T[inner], S=S[inner], ana=ana[inner], xc=xc, yc=yc, sl=sl,
                n_ana=int(ana[inner].sum()), n_wet=int((a[inner] >= qc.WET).sum()))


def cmd_anaprop(args) -> int:
    from matplotlib.colors import LogNorm
    plt = plt_setup()
    rows = []
    for text, lat, lon in args.case:
        lat, lon = float(lat), float(lon)
        if len(text) == 10:                        # a date: choose the hour
            day = dt.datetime.strptime(text, "%Y-%m-%d")
            best, key = None, None
            for k in range(1, 25):
                r = _anaprop_hour(day + dt.timedelta(hours=k), lat, lon, args.size, args.root)
                if r is None:
                    continue
                kk = (r["n_ana"], r["n_wet"])
                if key is None or kk > key:
                    best, key, t_end = r, kk, day + dt.timedelta(hours=k)
            r = best
        else:
            t_end = io.parse_date(text)
            r = _anaprop_hour(t_end, lat, lon, args.size, args.root)
        if r is None:
            print("no data for", text)
            return 1
        print(f"{t_end:%Y-%m-%dT%H}: {r['n_ana']} anaprop-like of {r['n_wet']} wet pixels")
        rows.append((t_end, r))
    n = len(rows)
    fig, ax = plt.subplots(n, 4, figsize=(16 / 2.54, (4.1 * n + 0.8) / 2.54), squeeze=False)
    fig.subplots_adjust(wspace=0.05, hspace=0.1)
    for k, (t_end, r) in enumerate(rows):
        xc, yc, sl = r["xc"], r["yc"], r["sl"]
        full = lambda v: _embed(v, sl, (yc.size, xc.size))
        a = r["a"]
        cov = np.isfinite(a)
        panels = [(np.where(a > 0, a, np.nan), dict(cmap="viridis", norm=LogNorm(0.1, 20)), "hourly value (mm/h)"),
                  (np.where(a > 0, r["T"], np.nan), dict(cmap="magma_r", vmin=0, vmax=0.8), "texture T"),
                  (np.where(a > 0, r["S"], np.nan), dict(cmap="RdBu_r", vmin=-1, vmax=1), "stationarity S"),
                  (np.where((a > 0) & ~r["ana"], a, np.nan), dict(cmap="viridis", norm=LogNorm(0.1, 20)),
                   "without anaprop-like")]
        for c, (v, kw, title) in enumerate(panels):
            q = ax[k, c]
            background(q, full(cov.astype(float)) > 0, xc, yc, sl)
            im = show(q, full(v), xc, yc, sl, **kw)
            if c == 0 and r["ana"].any():
                q.contour(xc[sl[1]], yc[sl[0]], r["ana"].astype(float), levels=[0.5], colors="red", linewidths=0.5)
            sites(q)
            if k == 0:
                q.set_title(title, fontsize=8)
            if c in (0, 1, 2):
                cax = q.inset_axes([0.06, 0.05, 0.5, 0.04])
                cb = fig.colorbar(im, cax=cax, orientation="horizontal")
                cb.ax.tick_params(labelsize=5)
                if c == 0:
                    log_ticks(cb, [0.1, 1, 10])
        ax[k, 0].set_ylabel(f"{t_end - dt.timedelta(hours=1):%Y-%m-%d %H}-{t_end:%H} UTC\n"
                            f"{r['n_ana']} of {r['n_wet']} wet px removed", fontsize=7)
    save(fig, args.png)
    return 0


def _embed(v, sl, shape):
    out = np.full(shape, np.nan, np.float32)
    out[sl] = v
    return out


def cmd_summary(args) -> int:
    """Re-plot static/monthly_summary.png from monthly_summary.csv and epochs.csv."""
    from acrr_norway import static
    sdir = os.path.join(args.out, "static")
    rows = list(csv.DictReader(open(os.path.join(sdir, "monthly_summary.csv"))))
    epochs = list(csv.DictReader(open(os.path.join(sdir, "epochs.csv"))))
    static.plot_summary(os.path.expanduser(args.png), rows, epochs)
    print("wrote", args.png)
    return 0


def daily_path(out, end):
    return os.path.join(out, "daily", f"{end:%Y}", f"{end:%m}", f"acrr_24h_{end:%Y%m%d%H}.nc")


def norm_path(out, end):
    return os.path.join(out, "norm", f"{end:%Y}", f"{end:%m}", f"acrr_24h_norm_{end:%Y%m%d%H}.nc")


# ---------------------------------------------------------------------------------
# qmaps
# ---------------------------------------------------------------------------------
def cmd_qmaps(args) -> int:
    import netCDF4
    from matplotlib.colors import LogNorm, ListedColormap
    from matplotlib.patches import Patch
    plt = plt_setup()
    files = sorted(glob.glob(os.path.join(args.out, "static", f"epoch_{args.epoch:02d}_*.nc")))
    if not files:
        print(f"no static/epoch_{args.epoch:02d}_*.nc in {args.out}")
        return 1
    with netCDF4.Dataset(files[0]) as nc:
        nc.set_auto_mask(False)
        xc, yc = grid_of(nc)
        cov = read2d(nc, "coverage") >= 0.5
        raz = read2d(nc, "ratio_az")
        qcs = np.asarray(nc["qc_static"][:]).astype(np.int64)
        nodes = [str(s) for s in netCDF4.chartostring(nc["node"][:])]
        fp = None
        if args.radar in nodes and "footprint" in nc.variables:
            fp = np.asarray(nc["footprint"][nodes.index(args.radar)])
        label = f"epoch {nc.epoch}: {nc.first_month}-{nc.last_month}"
    sl = bbox(cov)
    if args.zoom:
        sl = zoom_slices(xc, yc, *args.zoom)
    fig, ax = plt.subplots(1, 3, figsize=(16 / 2.54, 8.5 / 2.54))
    fig.subplots_adjust(wspace=0.04)
    background(ax[0], cov, xc, yc, sl)
    im = show(ax[0], np.where(cov, raz, np.nan), xc, yc, sl, cmap="RdBu_r", norm=LogNorm(0.25, 4))
    cax = ax[0].inset_axes([0.08, 0.06, 0.5, 0.035])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    log_ticks(cb, [0.25, 0.5, 1, 2, 4])
    cb.ax.tick_params(labelsize=6)
    cb.set_label("$R_{az}$", fontsize=7)
    ax[0].set_title("(a) azimuthal ratio")
    background(ax[1], cov, xc, yc, sl)
    cat = np.zeros(qcs.shape, np.float32)
    for k, (bit, _, _) in enumerate(reversed(FLAGS), start=1):      # masked flags drawn last
        cat[(qcs & bit) > 0] = k
    cols = ["none"] + [c for _, _, c in reversed(FLAGS)]
    show(ax[1], np.where(cat > 0, cat, np.nan), xc, yc, sl,
         cmap=ListedColormap(cols[1:]), vmin=0.5, vmax=len(FLAGS) + 0.5)
    ax[1].legend(handles=[Patch(color=c, label=n) for _, n, c in FLAGS], loc="lower right",
                 fontsize=6, frameon=True, framealpha=0.9)
    ax[1].set_title("(b) flags")
    background(ax[2], cov, xc, yc, sl)
    if fp is not None:
        show(ax[2], np.where(fp > 0, fp, np.nan), xc, yc, sl,
             cmap=ListedColormap(["#4f81bd", "#d62728"]), vmin=0.5, vmax=2.5)
        ax[2].legend(handles=[Patch(color="#4f81bd", label="no data"), Patch(color="#d62728", label="false zero")],
                     loc="lower right", fontsize=6, framealpha=0.9)
    else:
        ax[2].text(0.5, 0.5, f"no footprint for {args.radar}", transform=ax[2].transAxes, ha="center")
    ax[2].set_title(f"(c) footprint of {args.radar}")
    for k in ax:
        sites(k)
    fig.suptitle(label, fontsize=9)
    save(fig, args.png)
    return 0


# ---------------------------------------------------------------------------------
# window
# ---------------------------------------------------------------------------------
def cmd_window(args) -> int:
    import netCDF4
    from matplotlib.colors import LogNorm
    plt = plt_setup()
    end = io.parse_date(args.end)
    pd, pn = daily_path(args.out, end), norm_path(args.out, end)
    if not os.path.exists(pd):
        print("missing", pd)
        return 1
    with netCDF4.Dataset(pd) as nc:
        nc.set_auto_mask(False)
        xc, yc = grid_of(nc)
        f = {v: read2d(nc, v) for v in ("total", "max_1h", "n_wet_1", "n_valid")}
        lat = np.asarray(nc["latitude"][:])
    nrm = {}
    if os.path.exists(pn):
        with netCDF4.Dataset(pn) as nc:
            nc.set_auto_mask(False)
            nrm = {v: read2d(nc, v) for v in ("total_pct", "total_z")}
    cov = np.isfinite(f["n_valid"]) & (f["n_valid"] > 0)
    sl = bbox(cov)
    panels = [("total", "total (mm)", dict(cmap="viridis", norm=LogNorm(0.2, 100)), True),
              ("max_1h", "max_1h (mm/h)", dict(cmap="viridis", norm=LogNorm(0.1, io.LEVEL_MAX)), True),
              ("n_wet_1", "n_wet_1 (h)", dict(cmap="viridis", vmin=0, vmax=24), True),
              ("n_valid", "n_valid (h)", dict(cmap="cividis", vmin=0, vmax=24), False),
              ("total_pct", "total_pct", dict(cmap="BrBG", vmin=0, vmax=1), False),
              ("total_z", "total_z", dict(cmap="BrBG", vmin=-3, vmax=3), False)]
    fig, ax = plt.subplots(2, 3, figsize=(16 / 2.54, 15 / 2.54))
    fig.subplots_adjust(wspace=0.15, hspace=0.12)
    for k, (v, title, kw, wet_only) in zip(ax.ravel(), panels):
        a = f.get(v, nrm.get(v))
        background(k, cov, xc, yc, sl)
        if a is None:
            k.text(0.5, 0.5, "no norm file", transform=k.transAxes, ha="center")
        else:
            a = np.where(a > 0, a, np.nan) if (wet_only or v == "n_valid") else a
            im = show(k, a, xc, yc, sl, **kw)
            cb = fig.colorbar(im, ax=k, orientation="horizontal", fraction=0.045, pad=0.02)
            if v == "total":
                log_ticks(cb, [0.2, 1, 10, 100])
            elif v == "max_1h":
                log_ticks(cb, [0.1, 1, 10, 47.6])
            cb.ax.tick_params(labelsize=6)
        if np.ptp(lat[sl]) > 0:
            k.contour(xc[sl[1]], yc[sl[0]], lat[sl], levels=[60, 65, 70], colors="0.5", linewidths=0.4)
        k.set_title(title)
        sites(k)
    fig.suptitle(f"window {end - dt.timedelta(hours=24):%Y-%m-%d %H} - {end:%Y-%m-%d %H} UTC", fontsize=9)
    save(fig, args.png)
    return 0


# ---------------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------------
def cmd_compare(args) -> int:
    import netCDF4
    from matplotlib.colors import LogNorm
    from pyproj import Transformer
    plt = plt_setup()
    end = io.parse_date(args.end)
    start = end - dt.timedelta(hours=args.hours)
    pd = daily_path(args.out, end)
    if not os.path.exists(pd):
        print("missing", pd)
        return 1
    with netCDF4.Dataset(pd) as nc:
        nc.set_auto_mask(False)
        xc, yc = grid_of(nc)
        qc_tot = read2d(nc, "total")
    raw, n = None, None
    for h in io.iter_hours(start, end, root=args.root, log=None):
        a = h.data
        if raw is None:
            raw = np.zeros(a.shape, np.float64); n = np.zeros(a.shape, np.int16)
        ok = np.isfinite(a)
        raw[ok] += a[ok]; n += ok
    if raw is None:
        print("no hours read")
        return 1
    raw = np.where(n > 0, raw, np.nan)
    x0, y0 = Transformer.from_crs("EPSG:4326", radars.UTM33, always_xy=True).transform(args.lon, args.lat)
    i0 = int(np.argmin(np.abs(xc - x0 / 1000))); j0 = int(np.argmin(np.abs(yc - y0 / 1000)))
    h = args.size // 2
    sl = (slice(max(j0 - h, 0), j0 + h), slice(max(i0 - h, 0), i0 + h))
    diff = raw - np.where(np.isfinite(qc_tot), qc_tot, 0.0)
    vmax = float(np.nanpercentile(raw[sl], 99.9)) if np.isfinite(raw[sl]).any() else 100.0
    fig, ax = plt.subplots(1, 3, figsize=(16 / 2.54, 6.2 / 2.54))
    fig.subplots_adjust(wspace=0.05)
    for k, a, title in ((ax[0], raw, "(a) without QC"), (ax[1], qc_tot, "(b) after QC"),
                        (ax[2], diff, "(c) removed by QC")):
        background(k, np.isfinite(raw), xc, yc, sl)
        im = show(k, np.where(a > 0.2, a, np.nan), xc, yc, sl, cmap="viridis",
                  norm=LogNorm(0.2, max(vmax, 1.0)))
        k.set_title(title)
        sites(k)
        k.plot(x0 / 1000, y0 / 1000, "+", color="r", ms=6, mew=0.8)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03)
    cb.ax.minorticks_off()
    cb.set_label(f"window total (mm), {start:%Y-%m-%d %H} - {end:%Y-%m-%d %H} UTC")
    print(f"max without QC {np.nanmax(raw[sl]):.1f} mm, after QC {np.nanmax(qc_tot[sl]):.1f} mm")
    save(fig, args.png)
    return 0


# ---------------------------------------------------------------------------------
# qcstats
# ---------------------------------------------------------------------------------
QC_VARS = (("anaprop_hours", "anaprop (3)"), ("mask", "epoch mask (4)"), ("n_outage", "outages (5)"),
           ("n_sat_removed", "isolated saturation (6)"), ("n_speckle_removed", "speckle (7), set to 0"),
           ("persistent", "persistent echoes (8)"))


def cmd_qcstats(args) -> int:
    import netCDF4
    plt = plt_setup()
    files = sorted(glob.glob(os.path.join(args.out, "daily", "*", "*", "acrr_24h_*.nc")))[::args.step]
    if not files:
        print("no daily files")
        return 1
    acc = {}
    for i, p in enumerate(files):
        with netCDF4.Dataset(p) as nc:
            nc.set_auto_mask(False)
            year = int(str(nc.window_start)[:4]) if "window_start" in nc.ncattrs() else int(os.path.basename(p)[9:13])
            a = acc.setdefault(year, {k: 0.0 for k in ("valid", "frames", "hours", "windows")
                                      + tuple(v for v, _ in QC_VARS)})
            a["windows"] += 1
            nv = read2d(nc, "n_valid")
            ok = np.isfinite(nv)
            a["valid"] += float(np.nansum(nv))
            for v, _ in QC_VARS:
                if v == "mask":
                    if "qc_static" in nc.variables:
                        q = np.asarray(nc["qc_static"][0]).astype(np.int64)
                        a[v] += 24.0 * float(((q & MASK_BITS) > 0).sum())
                elif v == "persistent":
                    if "persistent_echo" in nc.variables:
                        a[v] += 24.0 * float(np.nansum(read2d(nc, "persistent_echo") > 0))
                elif v in nc.variables:
                    a[v] += float(np.nansum(np.where(ok, read2d(nc, v), 0)))
            a["frames"] += float(getattr(nc, "n_hours_rejected", 0))
            a["hours"] += float(getattr(nc, "n_hours_window", 24))
        if i % 200 == 0:
            print(f"{i}/{len(files)} {os.path.basename(p)}", flush=True)
    years = full_years({y: a["windows"] for y, a in acc.items()})
    rows = []
    for y in years:
        a = acc[y]
        den = a["valid"] + sum(a[v] for v, _ in QC_VARS if v != "n_speckle_removed")
        r = {"year": y, "windows": int(a["windows"]),
             "frames_rejected_permille": 1000 * a["frames"] / max(a["hours"], 1)}
        for v, _ in QC_VARS:
            r[f"{v}_permille"] = 1000 * a[v] / den if den else np.nan
        rows.append(r)
    csv_path = os.path.splitext(os.path.expanduser(args.png))[0] + ".csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", csv_path)
    fig, ax = plt.subplots(figsize=(16 / 2.54, 7 / 2.54))
    ax.plot(years, positive([r["frames_rejected_permille"] for r in rows]), "ks", ms=4, ls="none",
            label="frame tests (1, 2): share of hours")
    for v, lab in QC_VARS:
        ax.plot(years, positive([r[f"{v}_permille"] for r in rows]), marker="o", ms=3, label=lab)
    from matplotlib.ticker import MaxNLocator, LogFormatter
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(LogFormatter(labelOnlyBase=False, minor_thresholds=(2, 0.5)))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("per mille of pixel-hours")
    ax.set_xlabel("year (window start)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("data affected by each QC step" + ("" if args.step == 1 else f" (every {ordinal(args.step)} window)"))
    save(fig, args.png)
    return 0


# ---------------------------------------------------------------------------------
# clim
# ---------------------------------------------------------------------------------
def cmd_clim(args) -> int:
    import netCDF4
    from matplotlib.colors import LogNorm
    plt = plt_setup()
    files = sorted(glob.glob(os.path.join(args.out, "daily", "*", "*", "acrr_24h_*.nc")))[::args.step]
    if not files:
        print("no daily files")
        return 1
    s = n = None
    yr = {}
    for i, p in enumerate(files):
        end = dt.datetime.strptime(os.path.basename(p)[9:19], "%Y%m%d%H")
        year = (end - dt.timedelta(hours=24)).year
        with netCDF4.Dataset(p) as nc:
            nc.set_auto_mask(False)
            if s is None:
                xc, yc = grid_of(nc)
                s = np.zeros(nc["total"].shape[1:], np.float64); n = np.zeros(s.shape, np.int32)
            t = read2d(nc, "total")
        ok = np.isfinite(t)
        s[ok] += t[ok]; n += ok
        y = yr.setdefault(year, {"windows": 0, "raw": [0.0, 0], "z": [0.0, 0.0, 0], "p": [0.0, 0, 0]})
        y["windows"] += 1
        y["raw"][0] += float(t[ok].sum()); y["raw"][1] += int(ok.sum())
        pn = norm_path(args.out, end)
        if os.path.exists(pn):
            with netCDF4.Dataset(pn) as nc:
                nc.set_auto_mask(False)
                z = read2d(nc, "total_z")
                pc = read2d(nc, "total_pct")
            z = z[np.isfinite(z)]
            pc = pc[np.isfinite(pc)]
            y["z"][0] += float(z.sum()); y["z"][1] += float((z ** 2).sum()); y["z"][2] += z.size
            y["p"][0] += float(pc.sum()); y["p"][1] += int((pc > 0.9).sum()); y["p"][2] += pc.size
        if i % 200 == 0:
            print(f"{i}/{len(files)} {os.path.basename(p)}", flush=True)
    enough = n >= 0.5 * n.max()
    annual = np.where(enough, s / np.maximum(n, 1) * 365.25, np.nan)
    years = full_years({y: v["windows"] for y, v in yr.items()})

    def ratio(key, k, d):
        return np.array([yr[y][key][k] / yr[y][key][d] if yr[y][key][d] else np.nan for y in years])
    raw = ratio("raw", 0, 1)
    zm = ratio("z", 0, 2)
    zs = np.sqrt(np.maximum(ratio("z", 1, 2) - zm ** 2, 0))
    pm = ratio("p", 0, 2)
    p90 = ratio("p", 1, 2)
    fig = plt.figure(figsize=(16 / 2.54, 9 / 2.54))
    a0 = fig.add_axes([0.0, 0.05, 0.42, 0.88])
    sl = bbox(enough)
    background(a0, enough, xc, yc, sl)
    im = show(a0, annual, xc, yc, sl, cmap="viridis", norm=LogNorm(200, 4000))
    cb = fig.colorbar(im, ax=a0, orientation="horizontal", fraction=0.05, pad=0.02)
    log_ticks(cb, [200, 500, 1000, 2000, 4000])
    cb.set_label("mean annual total (mm), after QC")
    sites(a0)
    a0.set_title("(a) mean annual total")
    a1 = fig.add_axes([0.53, 0.15, 0.45, 0.75])
    a1.plot(years, raw / np.nanmean(raw), "o-", color="0.4", ms=3, label="raw total / mean of all years")
    a1.plot(years, pm, "o-", color="tab:blue", ms=3, label="mean of total_pct (expected 0.5)")
    a1.plot(years, p90, "s-", color="tab:green", ms=3, label="share of total_pct > 0.9 (expected 0.1)")
    for ref in (1.0, 0.5, 0.1):
        a1.axhline(ref, color="k", lw=0.5, ls=":")
    from matplotlib.ticker import MaxNLocator
    a1.xaxis.set_major_locator(MaxNLocator(integer=True))
    a1.set_ylim(0, 1.5)
    a1.set_xlabel("year (window start)")
    a1.legend(fontsize=6.5, frameon=False, loc="upper left")
    a1.grid(alpha=0.3)
    a1.set_title("(b) yearly means over the domain")
    save(fig, args.png)
    with open(os.path.splitext(os.path.expanduser(args.png))[0] + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["year", "windows", "raw_mean_total_mm", "mean_total_pct", "share_total_pct_gt_0.9",
                    "mean_total_z", "std_total_z"])
        for k, y in enumerate(years):
            w.writerow([y, yr[y]["windows"]] + [f"{v[k]:.4f}" for v in (raw, pm, p90, zm, zs)])
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=OUT, help="output directory of the chain")
    p.add_argument("--root", default=io.DEFAULT_ROOT, help="radar archive (compare only)")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("qmaps"); a.add_argument("--epoch", type=int, required=True)
    a.add_argument("--radar", default="noand")
    a.add_argument("--zoom", type=float, nargs=3, metavar=("LAT", "LON", "SIZE_KM"),
                   help="show only a box around a point"); a.set_defaults(func=cmd_qmaps)
    a = sub.add_parser("summary"); a.set_defaults(func=cmd_summary)
    a = sub.add_parser("anaprop"); a.add_argument("--case", nargs=3, action="append", required=True,
                                                  metavar=("TIME_OR_DATE", "LAT", "LON"))
    a.add_argument("--size", type=int, default=250, help="box size in km"); a.set_defaults(func=cmd_anaprop)
    a = sub.add_parser("window"); a.add_argument("--end", required=True); a.set_defaults(func=cmd_window)
    a = sub.add_parser("compare"); a.add_argument("--end", required=True)
    a.add_argument("--lat", type=float, required=True); a.add_argument("--lon", type=float, required=True)
    a.add_argument("--size", type=int, default=120, help="box size in km")
    a.add_argument("--hours", type=int, default=24); a.set_defaults(func=cmd_compare)
    a = sub.add_parser("qcstats"); a.add_argument("--step", type=int, default=3); a.set_defaults(func=cmd_qcstats)
    a = sub.add_parser("clim"); a.add_argument("--step", type=int, default=1); a.set_defaults(func=cmd_clim)
    for name, sp in sub.choices.items():
        sp.add_argument("--png", default=os.path.expanduser(f"~/acrr_fig_{name}.png"))
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
