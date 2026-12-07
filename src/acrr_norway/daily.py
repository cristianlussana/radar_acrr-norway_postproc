"""Window statistics (typically 24 h, 06-06 UTC) with quality control.

For a window [start, end] (hours whose accumulation interval lies inside it):

1. read the hours of the window plus BUFFER_HOURS on both sides;
2. frame QC: hours failing the saturation or jump tests (qc.py) -> missing;
3. static QC: pixels with qc_static & STATIC_MASK_BITS (clutter, hot, noisy sector)
   in the network epoch of the window -> missing;
4. outage QC (files with a radar list): pixels in the "false zero" footprint
   (footprint == 2) of a radar absent from the day's list -> missing;
5. pixel QC: isolated saturated pixels -> missing, speckle -> 0;
6. persistent echoes: pixels wet (>= 1 mm/h) in >= PERSIST_MIN_HOURS hours AND with
   a window total >= PERSIST_FACTOR x the neighbourhood median + PERSIST_MIN_EXCESS
   -> missing for the whole window (clutter appearing within an epoch, e.g. new wind farms, or clutter
   that comes and goes; real convective maxima last only a few hours).  Only small
   clusters (<= PERSIST_MAX_SIZE px) that stand out against the pixels directly around
   them (cluster max >= PERSIST_BORDER_FACTOR x their max) are removed, so edges and
   corners of real rain areas stay;
7. statistics over the window hours (NaN = missing);
   Before steps 3-6, anomalous-propagation clutter is removed hour by hour: wet
   pixels classified as anaprop-like (qc.clutter_indices / qc.anaprop_like: speckled
   AND standing still) are set missing (ANAPROP_ACTION = "missing") or 0 ("zero").
   Per window: anaprop_hours (hours removed), texture_mean, stationarity_mean.

The files are CF-1.8 with 2-D latitude/longitude auxiliary coordinates, so that they
can be read by the anemoi-datasets netcdf/xarray source.

Amount and count statistics are set to missing where fewer than
MIN_VALID_FRAC of the window hours are valid; n_valid is always written.

Output: OUT/daily/YYYY/MM/acrr_{N}h_{end:%Y%m%d%H}.nc (labelled by window end).
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import os
import resource
import time
from collections import OrderedDict

import numpy as np

from . import io, qc
from .static import QC_CLUTTER, QC_HOT, QC_NOISY, QC_SPOKE, QC_BLOCK, QC_STRONG, neighbourhood_median

BUFFER_HOURS = 3
ANAPROP_ACTION = "missing"            # "missing" | "zero" | "none" (diagnostic only)
STATIC_MASK_BITS = QC_CLUTTER | QC_HOT | QC_NOISY | QC_STRONG
PERSIST_MIN_HOURS = 8
PERSIST_FACTOR = 3.0
PERSIST_MIN_EXCESS = 20.0             # mm
PERSIST_WINDOW = 11                   # km (median sampled every 2 km)
PERSIST_MAX_SIZE = 30                 # px; larger connected areas (edges of real rain bands) kept
PERSIST_BORDER_FACTOR = 2.0           # cluster max >= this x max total of the pixels around it
MIN_VALID_FRAC = 0.83                 # 20 of 24 hours
WET_THRESHOLDS = (0.2, 0.5, 1.0, 2.0, 5.0)
SPELL_THRESHOLD = 0.2
NBH_RADII_KM = (5, 25)
NBH_WET_TOTAL = 1.0                   # mm, for the neighbourhood wet fraction


def log(msg: str) -> None:
    print(f"{dt.datetime.now(dt.timezone.utc):%H:%M:%S} {msg}", flush=True)


# ---------------------------------------------------------------------------------
# static maps
# ---------------------------------------------------------------------------------
class StaticMaps:
    """Per-epoch static fields, loaded lazily and cached."""

    def __init__(self, static_dir: str | None):
        self.dir = static_dir
        self.epochs = []
        self._cache = {}
        path = os.path.join(static_dir, "epochs.csv") if static_dir else None
        if path and os.path.exists(path):
            with open(path, newline="") as fh:
                self.epochs = list(csv.DictReader(fh))

    def for_month(self, yyyymm: str) -> dict | None:
        if not self.epochs:
            return None
        sel = None
        for e in self.epochs:
            if e["first_month"] <= yyyymm <= e["last_month"]:
                sel = e
        if sel is None:  # outside the analysed period: nearest epoch
            sel = self.epochs[0] if yyyymm < self.epochs[0]["first_month"] else self.epochs[-1]
        f = sel["file"]
        if f not in self._cache:
            import netCDF4
            with netCDF4.Dataset(os.path.join(self.dir, f)) as nc:
                nc.set_auto_mask(False)
                nodes = list(netCDF4.chartostring(nc["node"][:]))
                fp = nc["footprint"][:]
                self._cache = {f: {
                    "file": f,
                    "qc_static": nc["qc_static"][:],
                    "ratio_az": nc["ratio_az"][:],
                    "coverage": nc["coverage"][:],
                    "false_zero": {n: fp[j] == 2 for j, n in enumerate(nodes) if (fp[j] == 2).any()},
                }}
        return self._cache[f]


# ---------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------
def box_mean(x: np.ndarray, radius_km: int):
    """NaN-aware box mean over (2r+1) x (2r+1) km."""
    from scipy import ndimage
    ok = np.isfinite(x)
    size = 2 * radius_km + 1
    s = ndimage.uniform_filter(np.where(ok, x, 0.0).astype(np.float64), size, mode="constant")
    n = ndimage.uniform_filter(ok.astype(np.float64), size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(n > 0.25, s / n, np.nan)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------------
def process_window(start: dt.datetime, end: dt.datetime, hours: "OrderedDict[int, io.Hour]",
                   static: StaticMaps) -> dict:
    """QC + statistics for one window; `hours` must contain the window hours plus
    the buffer (missing hours simply absent)."""
    wanted = io.hours_in_window(start, end)
    nwin = len(wanted)
    buf = io.hours_in_window(start - dt.timedelta(hours=BUFFER_HOURS),
                             end + dt.timedelta(hours=BUFFER_HOURS))
    present = [e for e in buf if e in hours]
    if not any(e in hours for e in wanted):
        return {}
    any_h = hours[present[0]]
    shape = any_h.data.shape

    # ---- frame QC ---------------------------------------------------------------
    stats = {e: qc.frame_stats(hours[e].data) for e in present}
    bad = {e: qc.frame_saturation_bad(stats[e]) for e in present}
    # jump test on consecutive available hours (bad saturation frames excluded)
    seq = [e for e in present if not bad[e]]
    jump = qc.frame_jump_bad([stats[e] for e in seq])
    for e, j in zip(seq, jump):
        bad[e] = bad[e] or j
    rejected = [e for e in wanted if e in hours and bad[e]]

    # ---- static and outage masks ------------------------------------------------
    month = io.from_sec(wanted[-1] - 1).strftime("%Y%m")
    st = static.for_month(month) if static else None
    static_mask = None
    if st is not None:
        static_mask = (st["qc_static"] & STATIC_MASK_BITS) > 0

    # ---- hourly QC -> stack --------------------------------------------------------
    stack = np.full((nwin,) + shape, np.nan, np.float32)
    n_outage = np.zeros(shape, np.uint8)
    n_sat = np.zeros(shape, np.uint8)
    n_speckle = np.zeros(shape, np.uint8)
    absent_by_day = {}

    def clean(e):
        h = hours.get(e)
        if h is None or bad.get(e, True):
            return None
        return h.data

    wet_cache = {}

    def wet_of(e):
        if e not in wet_cache:
            wet_cache[e] = qc.wet_mask(clean(e))
        return wet_cache[e]

    n_anaprop = np.zeros(shape, np.uint8)
    tex_sum = np.zeros(shape, np.float32)
    stat_sum = np.zeros(shape, np.float32)
    n_tex = np.zeros(shape, np.uint8)
    n_stat = np.zeros(shape, np.uint8)

    for i, e in enumerate(wanted):
        a0 = clean(e)
        if a0 is None:
            continue
        T, S = qc.clutter_indices(a0, clean(e - io.HOUR))
        with np.errstate(invalid="ignore"):
            wet0 = a0 >= qc.WET
        okT = wet0 & ~np.isnan(T)
        okS = wet0 & ~np.isnan(S)
        tex_sum[okT] += T[okT]
        n_tex += okT
        stat_sum[okS] += S[okS]
        n_stat += okS
        hit = wet0 & qc.anaprop_like(T, S)
        del T, S
        a = a0.copy()
        if ANAPROP_ACTION != "none":
            n_anaprop += hit
            a[hit] = np.nan if ANAPROP_ACTION == "missing" else 0.0
        else:
            n_anaprop += hit
        h = hours[e]
        if static_mask is not None:
            a[static_mask] = np.nan
        if st is not None and h.info.nodes:
            absent = [n for n in io.KNOWN_NODES if n not in h.info.nodes]
            absent_by_day[f"{h.info.day:%Y%m%d}"] = absent
            for n in absent:
                fz = st["false_zero"].get(n)
                if fz is not None:
                    hit = fz & ~np.isnan(a)
                    n_outage += hit
                    a[hit] = np.nan
        sat = qc.isolated_saturation(a)
        n_sat += sat
        a[sat] = np.nan
        sp = qc.speckle(wet_of(e - io.HOUR), qc.wet_mask(a), wet_of(e + io.HOUR))
        n_speckle += sp
        a[sp] = 0.0
        stack[i] = a

    # ---- persistent echoes ------------------------------------------------------------
    raw_total = np.zeros(shape, np.float32)
    raw_n1 = np.zeros(shape, np.uint8)
    cov_any = np.zeros(shape, bool)
    for i in range(nwin):
        a = stack[i]
        v = ~np.isnan(a)
        cov_any |= v
        raw_total += np.where(v, a, np.float32(0))
        raw_n1 += v & (np.where(v, a, 0) >= 1.0 * (1 - 1e-4))
    cand = (raw_n1 >= PERSIST_MIN_HOURS) & (raw_total >= PERSIST_MIN_EXCESS)
    persistent = np.zeros(shape, bool)
    if cand.any():
        med_t = neighbourhood_median(raw_total, cov_any, PERSIST_WINDOW)
        persistent = cand & (raw_total >= PERSIST_FACTOR * med_t + PERSIST_MIN_EXCESS)
        if persistent.any():
            from scipy import ndimage
            st8 = np.ones((3, 3), bool)
            lab, n = ndimage.label(persistent, structure=st8)
            idx = np.arange(1, n + 1)
            sizes = ndimage.sum(persistent, lab, index=idx)
            cmax = ndimage.maximum(raw_total, lab, index=idx)
            # max total in the 1-px ring around each cluster
            ring_val = np.where(cov_any & ~persistent, raw_total, -1.0)
            grown = ndimage.grey_dilation(lab, footprint=st8)
            ring = (grown > 0) & (lab == 0)
            rmax = ndimage.maximum(ring_val, np.where(ring, grown, 0), index=idx)
            keep = np.zeros(n + 1, bool)
            keep[1:] = (sizes <= PERSIST_MAX_SIZE) & (cmax >= PERSIST_BORDER_FACTOR * np.maximum(rmax, 0))
            persistent = keep[lab]
        if persistent.any():
            stack[:, persistent] = np.nan
    del raw_total, raw_n1

    # ---- statistics (running accumulation, float32, low memory) -------------------
    n_valid = np.zeros(shape, np.uint8)
    total = np.zeros(shape, np.float32)
    max_1h = np.full(shape, -1.0, np.float32)
    hour_of_max = np.zeros(shape, np.uint8)
    wsum = np.zeros(shape, np.float32)
    top = [np.zeros(shape, np.float32) for _ in range(3)]      # running 3 largest
    n_thr = {thr: np.zeros(shape, np.uint8) for thr in WET_THRESHOLDS}
    n_sp = np.zeros(shape, np.uint8)
    run = np.zeros(shape, np.uint8)
    longest = np.zeros(shape, np.uint8)
    prev_wet = np.zeros(shape, bool)
    for i in range(nwin):
        a = stack[i]
        v = ~np.isnan(a)
        x = np.where(v, a, np.float32(0))
        n_valid += v
        total += x
        wsum += x * np.float32(i + 1)
        newmax = v & (x > max_1h)
        max_1h[newmax] = x[newmax]
        hour_of_max[newmax & (x > 0)] = i + 1
        lo = np.minimum(x, top[2])                      # insert x into the top-3 list
        top[2] = np.maximum(x, top[2])
        lo2 = np.minimum(top[2], top[1]); top[1] = np.maximum(top[2], top[1]); top[2] = lo2
        lo3 = np.minimum(top[1], top[0]); top[0] = np.maximum(top[1], top[0]); top[1] = lo3
        del lo
        for thr in WET_THRESHOLDS:
            n_thr[thr] += x >= thr * (1 - 1e-4)
        wet = v & (x >= SPELL_THRESHOLD * (1 - 1e-4))
        n_sp += wet & ~prev_wet
        run = np.where(wet, run + 1, 0).astype(np.uint8)
        np.maximum(longest, run, out=longest)
        prev_wet = wet
    del stack
    enough = n_valid >= MIN_VALID_FRAC * nwin
    wetpos = enough & (total > 0)
    safe = np.where(total > 0, total, np.float32(1))
    out = {"n_valid": n_valid,
           "total": np.where(enough, total, np.nan).astype(np.float32),
           "max_1h": np.where(enough & (max_1h >= 0), max_1h, np.nan).astype(np.float32)}
    for thr in WET_THRESHOLDS:
        out[f"n_wet_{thr:g}"] = np.where(enough, n_thr[thr], 255).astype(np.uint8)
    out["hour_of_max"] = np.where(wetpos, hour_of_max, 0).astype(np.uint8)
    out["time_centroid"] = np.where(wetpos, wsum / safe, np.nan).astype(np.float32)
    out["conc_max"] = np.where(wetpos, max_1h / safe, np.nan).astype(np.float32)
    out["conc_top3"] = np.where(wetpos, (top[0] + top[1] + top[2]) / safe, np.nan).astype(np.float32)
    out["n_spells"] = np.where(enough, n_sp, 255).astype(np.uint8)
    out["longest_spell"] = np.where(enough, longest, 255).astype(np.uint8)
    for r in NBH_RADII_KM:
        out[f"total_nbh{r}"] = box_mean(out["total"], r)
    wetf = np.where(np.isfinite(out["total"]), (out["total"] >= NBH_WET_TOTAL).astype(np.float32), np.nan)
    out[f"wetfrac_nbh{NBH_RADII_KM[-1]}"] = box_mean(wetf, NBH_RADII_KM[-1])
    with np.errstate(invalid="ignore", divide="ignore"):
        out["texture_mean"] = np.where(n_tex > 0, tex_sum / n_tex, np.nan).astype(np.float32)
        out["stationarity_mean"] = np.where(n_stat > 0, stat_sum / n_stat, np.nan).astype(np.float32)
    out["anaprop_hours"] = n_anaprop
    out["persistent_echo"] = persistent.astype(np.uint8)
    out["n_outage"] = n_outage
    out["n_sat_removed"] = n_sat
    out["n_speckle_removed"] = n_speckle
    if st is not None:
        out["qc_static"] = st["qc_static"]
        out["ratio_az"] = st["ratio_az"].astype(np.float32)
    meta = {
        "window_start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_hours_window": nwin,
        "n_hours_read": int(sum(e in hours for e in wanted)),
        "n_hours_rejected": len(rejected),
        "n_persistent_echo_px": int(persistent.sum()),
        "rejected_hours": " ".join(io.iso(e) for e in rejected),
        "missing_hours": " ".join(io.iso(e) for e in wanted if e not in hours),
        "formats": " ".join(sorted({hours[e].info.fmt for e in wanted if e in hours})),
        "static_epoch_file": st["file"] if st else "none",
        "static_mask_bits": STATIC_MASK_BITS if st else 0,
        "anaprop_action": ANAPROP_ACTION,
        "absent_radars": "; ".join(f"{d}:{','.join(v)}" for d, v in sorted(absent_by_day.items())),
        "min_valid_hours": int(np.ceil(MIN_VALID_FRAC * nwin)),
    }
    return {"fields": out, "meta": meta, "grid_from": any_h.info.path}


ATTRS = {
    "n_valid": dict(long_name="valid hours in the window after QC"),
    "total": dict(units="mm", long_name="accumulated precipitation over valid hours"),
    "max_1h": dict(units="mm/h", long_name="maximum hourly value"),
    "hour_of_max": dict(long_name="hour (1 = first hour of the window) of the maximum; 0 = dry"),
    "time_centroid": dict(long_name="precipitation-weighted mean hour (1..N)"),
    "conc_max": dict(long_name="max_1h / total"),
    "conc_top3": dict(long_name="share of total in the 3 wettest hours"),
    "n_spells": dict(long_name=f"number of wet spells (>= {SPELL_THRESHOLD} mm/h)"),
    "longest_spell": dict(units="h", long_name=f"longest wet spell (>= {SPELL_THRESHOLD} mm/h)"),
    "n_outage": dict(long_name="hours set missing because a radar was absent (false-zero footprint)"),
    "persistent_echo": dict(long_name="1: pixel set missing for the window (persistent echo)"),
    "texture_mean": dict(long_name="mean over wet hours of the clutter texture index (qc.clutter_indices)",
                         comment="rain ~0-0.15, speckled/streaky clutter > 0.25"),
    "stationarity_mean": dict(long_name="mean over wet hours of the clutter stationarity index",
                              comment="correlation of the small-scale structure with the previous hour; "
                                      "moving rain ~0-0.3, standing clutter > 0.5"),
    "anaprop_hours": dict(long_name="hours with an anaprop-like echo removed (see anaprop_action)",
                          comment=f"stationarity >= {qc.ANAPROP_S} and texture >= {qc.ANAPROP_T}, "
                                  f"or texture >= {qc.ANAPROP_T_ALONE} without previous hour"),
    "n_sat_removed": dict(long_name="hours with an isolated saturated value set missing"),
    "n_speckle_removed": dict(long_name="hours with an isolated echo set to 0"),
    "qc_static": dict(long_name="static quality flags of the network epoch",
                      flag_masks=np.array([QC_CLUTTER, QC_SPOKE, QC_BLOCK, QC_HOT, QC_NOISY, QC_STRONG],
                                          np.uint8),
                      flag_meanings="clutter spoke blockage hot_pixel noisy_sector strong"),
    "ratio_az": dict(long_name="static wet frequency / azimuthal reference (1 = normal)"),
}


# decimal digits kept for each float variable (values are rounded before compression)
DIGITS = {"total": 2, "max_1h": 2, "total_nbh5": 2, "total_nbh25": 2, "time_centroid": 2,
          "conc_max": 3, "conc_top3": 3, "wetfrac_nbh25": 3, "ratio_az": 2,
          "texture_mean": 2, "stationarity_mean": 2}
_LATLON = {}


def latlon(xc, yc, proj4: str):
    key = (len(xc), len(yc), float(xc[0]), float(yc[0]))
    if key not in _LATLON:
        from pyproj import Transformer
        tr = Transformer.from_crs(proj4, "EPSG:4326", always_xy=True)
        X, Y = np.meshgrid(np.asarray(xc, np.float64), np.asarray(yc, np.float64))
        lon, lat = tr.transform(X, Y)
        _LATLON.clear()
        _LATLON[key] = (lat.astype(np.float32), lon.astype(np.float32))
    return _LATLON[key]


def write_window(path: str, res: dict, harmonize: bool = True):
    import netCDF4
    from . import radars
    g = io.read_grid(res["grid_from"])
    proj4 = g["projection"].get("proj4", radars.UTM33) if g["projection"] else radars.UTM33
    lat, lon = latlon(g["Xc"], g["Yc"], proj4)
    f = res["fields"]
    ny, nx = f["n_valid"].shape
    tmp = path + ".tmp"
    kw = dict(zlib=True, complevel=4, shuffle=True)
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as nc:
        nc.createDimension("time", 1)
        nc.createDimension("nv", 2)
        nc.createDimension("Yc", ny)
        nc.createDimension("Xc", nx)
        t0 = io.to_sec(dt.datetime.strptime(res["meta"]["window_start"], "%Y-%m-%dT%H:%M:%SZ"))
        t1 = io.to_sec(dt.datetime.strptime(res["meta"]["window_end"], "%Y-%m-%dT%H:%M:%SZ"))
        v = nc.createVariable("time", "i8", ("time",))
        v[:] = [t1]
        v.setncatts({"units": "seconds since 1970-01-01 00:00:00", "standard_name": "time",
                     "calendar": "standard", "axis": "T",
                     "bounds": "time_bnds", "long_name": "end of the window"})
        v = nc.createVariable("time_bnds", "i8", ("time", "nv"))
        v[:] = [[t0, t1]]
        v = nc.createVariable("Xc", "f4", ("Xc",)); v[:] = g["Xc"]
        v.setncatts({"axis": "X", "standard_name": "projection_x_coordinate", "units": "m"})
        v = nc.createVariable("Yc", "f4", ("Yc",)); v[:] = g["Yc"]
        v.setncatts({"axis": "Y", "standard_name": "projection_y_coordinate", "units": "m"})
        p = nc.createVariable("projection_utm", "i4")
        if g["projection"]:
            p.setncatts(g["projection"])
        for name, data, sn, un in (("latitude", lat, "latitude", "degrees_north"),
                                   ("longitude", lon, "longitude", "degrees_east")):
            v = nc.createVariable(name, "f4", ("Yc", "Xc"), least_significant_digit=4, **kw)
            v[:] = data
            v.setncatts({"standard_name": sn, "units": un, "long_name": sn})
        for name, data in f.items():
            if data.dtype == np.uint8:
                fill = np.uint8(255) if name.startswith(("n_wet", "n_spells", "longest")) else None
                x = nc.createVariable(name, "u1", ("time", "Yc", "Xc"), fill_value=fill, **kw)
            else:
                x = nc.createVariable(name, "f4", ("time", "Yc", "Xc"),
                                      fill_value=np.float32(np.nan),
                                      least_significant_digit=DIGITS.get(name), **kw)
            x[0] = data
            x.grid_mapping = "projection_utm"
            x.coordinates = "latitude longitude"
            attrs = dict(ATTRS.get(name, {}))
            if name.startswith("n_wet_"):
                attrs = dict(long_name=f"hours >= {name[6:]} mm/h")
            elif name.startswith("total_nbh"):
                attrs = dict(units="mm", long_name=f"mean total in a {name[9:]} km radius box")
            elif name.startswith("wetfrac_nbh"):
                attrs = dict(long_name=f"fraction of pixels with total >= {NBH_WET_TOTAL} mm "
                                       f"in a {name[11:]} km radius box")
            x.setncatts(attrs)
        nc.setncatts({**res["meta"],
                      "title": "Radar ACRR-1h composite: window statistics with QC",
                      "source_product": io.PRODUCT,
                      "harmonized_to_8bit_levels": int(harmonize),
                      "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} acrr_norway daily",
                      "Conventions": "CF-1.8"})
    os.replace(tmp, path)


def out_path(out: str, end: dt.datetime, nhours: int) -> str:
    return os.path.join(out, "daily", f"{end:%Y}", f"{end:%m}", f"acrr_{nhours}h_{end:%Y%m%d%H}.nc")


def run_windows(windows: list[tuple[dt.datetime, dt.datetime]], root: str, out: str,
                static_dir: str | None, overwrite: bool = False, harmonize: bool = True) -> int:
    """Process windows in time order, reading every hour once (rolling buffer)."""
    t0 = time.time()
    todo = []
    for s, e in windows:
        p = out_path(out, e, int((e - s).total_seconds() // 3600))
        if os.path.exists(p) and not overwrite:
            log(f"exists, skipping {p}")
            continue
        todo.append((s, e, p))
    if not todo:
        return 0
    static = StaticMaps(static_dir)
    if not static.epochs:
        log("WARNING: no static maps (epochs.csv) found: static and outage QC disabled")
    first = todo[0][0] - dt.timedelta(hours=BUFFER_HOURS)
    last = todo[-1][1] + dt.timedelta(hours=BUFFER_HOURS)
    hours: OrderedDict = OrderedDict()
    it = io.iter_hours(first, last, root=root, harmonize=harmonize, log=log)
    exhausted = False
    pending = None
    for s, e, p in todo:
        need_until = io.to_sec(e) + BUFFER_HOURS * io.HOUR
        while not exhausted:
            if pending is None:
                try:
                    pending = next(it)
                except StopIteration:
                    exhausted = True
                    break
            if pending.end > need_until:
                break
            hours[pending.end] = pending
            pending = None
        keep_from = io.to_sec(s) - BUFFER_HOURS * io.HOUR
        for k in [k for k in hours if k <= keep_from]:
            del hours[k]
        res = process_window(s, e, hours, static)
        if not res:
            log(f"no data for window {s:%Y-%m-%dT%H}..{e:%Y-%m-%dT%H}")
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        write_window(p, res, harmonize)
        m = res["meta"]
        log(f"wrote {os.path.basename(p)}: {m['n_hours_read']}/{m['n_hours_window']} h, "
            f"rejected {m['n_hours_rejected']} [{m['rejected_hours']}], "
            f"persistent echo px {m['n_persistent_echo_px']}, static {m['static_epoch_file']}")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    log(f"{len(todo)} windows in {time.time() - t0:.0f}s, peak memory {peak:.0f} MB")
    return 0


def month_windows(year: int, month: int, end_hour: int = 6, nhours: int = 24):
    """Windows whose end falls in the given month at end_hour."""
    d = dt.datetime(year, month, 1, end_hour)
    out = []
    while d.month == month:
        out.append((d - dt.timedelta(hours=nhours), d))
        d += dt.timedelta(days=1)
    return out
