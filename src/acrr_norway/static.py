"""Analysis of the monthly scans: network epochs, radar footprints and static
quality maps.

Pass A (all months)
  * monthly "seen" mask: pixel valid in >= SEEN_FRAC of the hours read;
  * per pixel, first and last month of *stable* coverage (seen in >= 3 of 4
    consecutive months), so outages of days or weeks are ignored;
  * a new **network epoch** starts in a month where >= EPOCH_MIN_PX pixels start or
    stop being covered for good, or at a FORCED_BOUNDARIES month (format change).
    Boundaries closer than MIN_EPOCH_MONTHS are merged.

Pass B (all months)
  * monthly summary over the common region (csv + png);
  * per epoch, per-pixel sums -> one netCDF per epoch with
      coverage           fraction of months with the pixel seen
      freq_ge_0.1 / 1    wet-hour frequency
      mean_rate          mean hourly value
      nearest_radar, radar_dist, radar_az, n_radars_in_range   geometry
      ratio_local        freq / median of a 21 km neighbourhood (compact clutter)
      ratio_az           freq / median over +-22 deg azimuth and +-2 km range of
                         the nearest radar (spokes > 1, blocked sectors < 1)
      noise_az           local std of log(ratio_az) (noisy sectors)
      top_rate           fraction of hours at the 47.62 mm/h saturation level
      qc_static          bit flags: 1 clutter, 2 spoke, 4 blockage, 8 hot pixel,
                         16 noisy sector, 32 strong (ratio_az > 2: e.g. wind farms)
      per radar (new format only):
      absent_valid_frac  valid hours while the radar is absent / absent hours
      absent_ratio       wet freq. while absent / while present (valid hours only)
      footprint          1 = area becomes no-data when the radar is absent,
                         2 = area becomes 0 mm (false dry) when the radar is absent

Outputs in OUT/static/: monthly_summary.csv/.png, epochs.csv, epoch_NN_*.nc
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import os
import resource
import time

import numpy as np

from . import io, radars
from .scan import THRESHOLDS

SEEN_FRAC = 0.25          # pixel "seen" in a month if valid in >= 25% of hours read
COV_FRAC = 0.9            # pixel "covered" (for counts) if valid in >= 90% of hours
EPOCH_MIN_PX = 5000       # pixels starting/stopping coverage for good -> new epoch
MIN_EPOCH_MONTHS = 3
# known events (first month of the new epoch):
#   201708  new value format (8-bit log levels, radar lists) from 2017-07-25
#   202607  Stad (nosta) sector 218-271 deg blanked from 2026-06-27 (construction),
#           "until further notice" (MET Norway radar status feed)
FORCED_BOUNDARIES = ("201708", "202607")
END_GUARD_MONTHS = 6      # no "stop coverage" boundaries in the last months of the archive
LOCAL_WINDOW = 21         # km, neighbourhood for ratio_local (sampled every 2 km)
CLUTTER_RATIO = 2.5
CLUTTER_MIN_EXCESS = 0.02
SPOKE_RATIO = 1.5
SPOKE_MIN_EXCESS = 0.01
STRONG_RATIO = 2.0        # ratio_az above this: masked in the daily QC (wind farms, masts)
STRONG_MIN_EXCESS = 0.02
BLOCK_RATIO = 0.6
BLOCK_MIN_REF = 0.02
NOISE_WINDOW = 11         # km
NOISE_STD = 0.4           # std of log(ratio_az)
HOT_TOP_RATE = 1e-3
FOOT_MIN_HOURS = 168
FOOT_NODATA_FRAC = 0.5    # valid while absent / absent hours below this -> no-data
FOOT_RATIO = 0.25
FOOT_MIN_FREQ = 0.01
FOOT_MIN_SIZE = 50


def footprint_allowed(code: str, active: dict, absent_hours: int, present_hours: int) -> bool:
    """A footprint is computed only for a radar that is active in the epoch (its own
    coverage is in the archive) and that is both absent and present for at least
    FOOT_MIN_HOURS.  A radar that is listed as absent but does not contribute (e.g.
    Rassegalvarri before 2025-08) has no outages to correct; its rare "present" hours
    are a small, weather-dependent sample, and comparing with them flagged large
    false-zero areas that were then masked on almost every day."""
    return (bool(active.get(code, False)) and absent_hours >= FOOT_MIN_HOURS
            and present_hours >= FOOT_MIN_HOURS)

QC_CLUTTER, QC_SPOKE, QC_BLOCK, QC_HOT, QC_NOISY, QC_STRONG = 1, 2, 4, 8, 16, 32

I01 = THRESHOLDS.index(0.1)
I1 = THRESHOLDS.index(1.0)


def log(msg: str) -> None:
    print(f"{dt.datetime.now(dt.timezone.utc):%H:%M:%S} {msg}", flush=True)


def list_scans(out: str) -> list[str]:
    return sorted(glob.glob(os.path.join(out, "scan", "*", "acrr_scan_[0-9]*.nc")))


def _open(path):
    import netCDF4
    nc = netCDF4.Dataset(path)
    nc.set_auto_mask(False)
    return nc


def _month_label(path: str) -> str:
    return os.path.basename(path)[len("acrr_scan_"):-3]


# ---------------------------------------------------------------------------------
# spatial helpers
# ---------------------------------------------------------------------------------
def neighbourhood_median(field, valid, window=LOCAL_WINDOW):
    """Median over a window x window km neighbourhood sampled every 2 km; pixels
    outside `valid` are filled with the nearest valid value first."""
    from scipy import ndimage
    if not valid.any():
        return np.full(field.shape, np.nan, np.float32)
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = field[tuple(idx)].astype(np.float32)
    fp = np.zeros((window, window), bool)
    fp[::2, ::2] = True
    med = ndimage.median_filter(filled, footprint=fp, mode="nearest")
    return np.where(valid, med, np.nan).astype(np.float32)


def local_std(x, valid, window=NOISE_WINDOW):
    """Standard deviation of x over window x window pixels (valid pixels only)."""
    from scipy import ndimage
    ok = valid & np.isfinite(x)
    x0 = np.where(ok, x, 0.0).astype(np.float64)
    n = ndimage.uniform_filter(ok.astype(np.float64), window, mode="constant")
    s1 = ndimage.uniform_filter(x0, window, mode="constant")
    s2 = ndimage.uniform_filter(x0 * x0, window, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        var = np.maximum(s2 / n - mean * mean, 0.0)
        out = np.where(ok & (n > 0.3), np.sqrt(var), np.nan)
    return out.astype(np.float32)


def clean_mask(mask, min_size=FOOT_MIN_SIZE):
    from scipy import ndimage
    m = ndimage.binary_opening(mask, structure=np.ones((3, 3), bool))
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_size
    return keep[lab]


# ---------------------------------------------------------------------------------
# epochs
# ---------------------------------------------------------------------------------
def stable_onsets(seen_packed: np.ndarray, npix: int, chunk_bytes: int = 32768):
    """Histograms (per month) of pixels starting / ending stable coverage.

    seen_packed: (T, nbytes) np.packbits of the monthly seen masks.
    Stable: seen in >= 3 of 4 consecutive months.  Returns (onset, end) where
    onset[t] = pixels whose stable coverage starts at month t, end[t] = pixels
    whose stable coverage ends with month t-1 (i.e. not covered from t on).
    """
    T = seen_packed.shape[0]
    onset = np.zeros(T + 1, np.int64)
    end = np.zeros(T + 1, np.int64)
    if T < 4:
        return onset[:T], end[:T]
    for b0 in range(0, seen_packed.shape[1], chunk_bytes):
        bits = np.unpackbits(seen_packed[:, b0:b0 + chunk_bytes], axis=1)
        n_here = min(bits.shape[1], npix - b0 * 8)
        if n_here <= 0:
            break
        m = bits[:, :n_here].astype(np.int8)
        cs = np.concatenate([np.zeros((1, n_here), np.int16), np.cumsum(m, axis=0, dtype=np.int16)])
        win_ok = (cs[4:] - cs[:-4]) >= 3                      # windows starting at s = 0..T-4
        in_win = np.zeros((T, n_here), bool)
        for k in range(4):
            in_win[k:k + win_ok.shape[0]] |= win_ok
        stable = in_win & (m > 0)
        anyst = stable.any(axis=0)
        first = np.argmax(stable, axis=0)
        last = T - 1 - np.argmax(stable[::-1], axis=0)
        np.add.at(onset, first[anyst], 1)
        np.add.at(end, last[anyst] + 1, 1)
    return onset[:T], end[:T]


def epoch_boundaries(months: list[str], onset, end) -> list[int]:
    T = len(months)
    cand = set()
    for t in range(4, T):                 # ignore start-up of the archive
        if onset[t] >= EPOCH_MIN_PX:
            cand.add(t)
    for t in range(1, T - END_GUARD_MONTHS):  # last months: a long outage looks like a stop
        if end[t] >= EPOCH_MIN_PX:
            cand.add(t)
    forced = {months.index(m) for m in FORCED_BOUNDARIES if m in months}
    bounds = [0]
    for t in sorted((cand | forced) - {0}):
        if t - bounds[-1] >= MIN_EPOCH_MONTHS:
            bounds.append(t)
        elif t in forced:
            if bounds[-1] != 0 and bounds[-1] not in forced:
                bounds[-1] = t            # forced boundary replaces a close candidate
            else:
                bounds.append(t)
    return bounds


# ---------------------------------------------------------------------------------
class EpochAccumulator:
    def __init__(self, shape, nodes):
        self.shape, self.nodes = shape, nodes
        self.months = []
        self.n_seen_months = np.zeros(shape, np.uint16)
        self.N = np.zeros(shape, np.uint32)
        self.W01 = np.zeros(shape, np.uint32)
        self.W1 = np.zeros(shape, np.uint32)
        self.tot = np.zeros(shape, np.float64)
        self.top = np.zeros(shape, np.uint32)
        self.A = np.zeros((len(nodes),) + shape, np.uint32)
        self.V = np.zeros((len(nodes),) + shape, np.uint32)
        self.H = np.zeros(len(nodes), np.int64)
        self.has_valid = True
        self.hours = 0
        self.formats = {}

    def add(self, label, nc, seen):
        self.months.append(label)
        self.n_seen_months += seen
        nv = nc["n_valid"][:]
        self.N += nv
        ge = nc["n_ge"]
        self.W01 += ge[I01, :, :]
        self.W1 += ge[I1, :, :]
        t = nc["total"][:]
        self.tot += np.where(np.isnan(t), 0.0, t)
        self.top += nc["n_top"][:]
        self.hours += int(nc.n_hours_read)
        has_v = "node_absent_valid" in nc.variables
        self.has_valid &= has_v
        for j in range(len(self.nodes)):
            h = int(nc["node_absent_hours"][j])
            if h:
                self.H[j] += h
                self.A[j] += nc["node_absent_wet"][j, :, :]
                if has_v:
                    self.V[j] += nc["node_absent_valid"][j, :, :]
                else:
                    self.V[j] += np.minimum(nv, h).astype(np.uint32)
        for item in str(getattr(nc, "formats", "")).split(";"):
            if ":" in item:
                k, v = item.split(":")
                self.formats[k] = self.formats.get(k, 0) + int(v)

    def products(self, xc, yc, sites) -> dict:
        nm = max(len(self.months), 1)
        coverage = (self.n_seen_months / nm).astype(np.float32)
        valid = coverage >= 0.5
        N = self.N.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            f01 = np.where(valid, self.W01 / N, np.nan).astype(np.float32)
            f1 = np.where(valid, self.W1 / N, np.nan).astype(np.float32)
            mean_rate = np.where(valid, self.tot / N, np.nan).astype(np.float32)
            top_rate = np.where(valid, self.top / N, np.nan).astype(np.float32)

        # radars active in this epoch: >= 50 % of the pixels seen only by them covered
        idx_all, _, _, n_in = radars.nearest_radar(xc, yc, sites)
        active = {}
        for k, c in enumerate(sites):
            own = (idx_all == k) & (n_in == 1)
            active[c] = bool(own.sum() < 500 or valid[own].mean() >= 0.5)
        act_sites = {c: xy for c, xy in sites.items() if active[c]}
        idx, dist, az, n_in = radars.nearest_radar(xc, yc, act_sites)

        med = neighbourhood_median(np.nan_to_num(f01), valid)
        ref = radars.azimuthal_reference(f01, valid, idx, dist, az, len(act_sites))
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio_local = np.where(valid & (med > 0), f01 / med, np.nan).astype(np.float32)
            ratio_az = np.where(valid & (ref > 0), f01 / ref, np.nan).astype(np.float32)
            noise = local_std(np.log(np.clip(ratio_az, 1e-3, None)), valid & np.isfinite(ratio_az))
        qc = np.zeros(self.shape, np.uint8)
        qc[valid & (ratio_local > CLUTTER_RATIO) & (f01 - med > CLUTTER_MIN_EXCESS)] |= QC_CLUTTER
        qc[valid & (ratio_az > SPOKE_RATIO) & (f01 - ref > SPOKE_MIN_EXCESS)] |= QC_SPOKE
        qc[valid & (ratio_az < BLOCK_RATIO) & (ref > BLOCK_MIN_REF)] |= QC_BLOCK
        qc[valid & (top_rate > HOT_TOP_RATE)] |= QC_HOT
        qc[valid & (noise > NOISE_STD)] |= QC_NOISY
        qc[valid & (ratio_az > STRONG_RATIO) & (f01 - ref > STRONG_MIN_EXCESS)] |= QC_STRONG

        nn = len(self.nodes)
        absent_ratio = np.full((nn,) + self.shape, np.nan, np.float32)
        absent_vfrac = np.full((nn,) + self.shape, np.nan, np.float32)
        footprint = np.zeros((nn,) + self.shape, np.uint8)
        hours_with_lists = self.formats.get("new", 0)
        for j in range(nn):
            H = self.H[j]
            present = hours_with_lists - H
            if not footprint_allowed(self.nodes[j], active, H, present):
                continue
            V = self.V[j].astype(np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                vfrac = np.where(valid, V / H, np.nan)
                f_abs = self.A[j] / V
                f_pres = (self.W01.astype(np.float64) - self.A[j]) / (N - V)
                r = np.where(valid & (f_pres >= FOOT_MIN_FREQ) & (V > 0), f_abs / f_pres, np.nan)
            absent_vfrac[j] = vfrac
            absent_ratio[j] = r
            nodata = clean_mask(np.nan_to_num(vfrac, nan=1.0) < FOOT_NODATA_FRAC)
            zero = clean_mask((np.nan_to_num(vfrac, nan=0.0) >= FOOT_NODATA_FRAC)
                              & (np.nan_to_num(r, nan=1.0) < FOOT_RATIO))
            footprint[j][nodata] = 1
            footprint[j][zero] = 2
        return dict(coverage=coverage, freq_ge_01=f01, freq_ge_1=f1, mean_rate=mean_rate,
                    median_local=med, ref_az=ref, ratio_local=ratio_local, ratio_az=ratio_az,
                    noise_az=noise, top_rate=top_rate, qc_static=qc,
                    nearest_radar=idx, radar_dist=dist, radar_az=az, n_radars_in_range=n_in,
                    active=active, act_codes=list(act_sites),
                    absent_ratio=absent_ratio, absent_vfrac=absent_vfrac, footprint=footprint)


def write_epoch(path, k, acc: EpochAccumulator, grid_from: str, sites: dict):
    import netCDF4
    with _open(grid_from) as g:
        xc, yc = g["Xc"][:], g["Yc"][:]
        proj = {a: g["projection_utm"].getncattr(a) for a in g["projection_utm"].ncattrs()}
    p = acc.products(xc, yc, sites)
    ny, nx = acc.shape
    tmp = path + ".tmp"
    kw = dict(zlib=True, complevel=4, shuffle=True)
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as nc:
        nc.createDimension("Yc", ny)
        nc.createDimension("Xc", nx)
        nc.createDimension("node", len(acc.nodes))
        nc.createDimension("nchar", 8)
        v = nc.createVariable("Xc", "f4", ("Xc",)); v[:] = xc
        v.setncatts({"axis": "X", "standard_name": "projection_x_coordinate", "units": "m"})
        v = nc.createVariable("Yc", "f4", ("Yc",)); v[:] = yc
        v.setncatts({"axis": "Y", "standard_name": "projection_y_coordinate", "units": "m"})
        v = nc.createVariable("projection_utm", "i4"); v.setncatts(proj)
        v = nc.createVariable("node", "S1", ("node", "nchar"))
        v[:] = netCDF4.stringtochar(np.array(acc.nodes, dtype="S8"))
        v = nc.createVariable("absent_hours", "i4", ("node",)); v[:] = acc.H

        def var(name, data, dims=("Yc", "Xc"), **attrs):
            if data.dtype == np.uint8:
                dtype, fill = "u1", None
            elif data.dtype == np.int8:
                dtype, fill = "i1", None
            else:
                dtype, fill = "f4", np.float32(np.nan)
            x = nc.createVariable(name, dtype, dims, fill_value=fill, **kw)
            x[:] = data
            x.grid_mapping = "projection_utm"
            x.setncatts(attrs)

        var("coverage", p["coverage"], long_name="fraction of months with the pixel seen")
        var("freq_ge_0.1", p["freq_ge_01"], long_name="fraction of valid hours >= 0.1 mm/h")
        var("freq_ge_1", p["freq_ge_1"], long_name="fraction of valid hours >= 1 mm/h")
        var("mean_rate", p["mean_rate"], units="mm/h", long_name="mean hourly value")
        var("nearest_radar", p["nearest_radar"],
            long_name="index of nearest active radar (-1: none within range)",
            radars=" ".join(p["act_codes"]))
        var("radar_dist", p["radar_dist"], units="km", long_name="distance to nearest radar")
        var("radar_az", p["radar_az"], units="degree", long_name="azimuth from nearest radar")
        var("n_radars_in_range", p["n_radars_in_range"],
            long_name=f"number of active radars within {radars.MAX_RANGE_KM:g} km")
        var("median_local", p["median_local"], long_name=f"{LOCAL_WINDOW} km median of freq_ge_0.1")
        var("ratio_local", p["ratio_local"], long_name="freq_ge_0.1 / median_local")
        var("ref_az", p["ref_az"], long_name="azimuthal (+-22 deg, +-2 km) median of freq_ge_0.1")
        var("ratio_az", p["ratio_az"], long_name="freq_ge_0.1 / ref_az (spokes > 1, blockage < 1)")
        var("noise_az", p["noise_az"], long_name=f"std of log(ratio_az) over {NOISE_WINDOW} km")
        var("top_rate", p["top_rate"], long_name="fraction of valid hours at saturation level")
        var("qc_static", p["qc_static"],
            long_name="static quality flags",
            flag_masks=np.array([QC_CLUTTER, QC_SPOKE, QC_BLOCK, QC_HOT, QC_NOISY, QC_STRONG],
                                np.uint8),
            flag_meanings="clutter spoke blockage hot_pixel noisy_sector strong",
            comment=(f"clutter: ratio_local>{CLUTTER_RATIO}; spoke: ratio_az>{SPOKE_RATIO}; "
                     f"blockage: ratio_az<{BLOCK_RATIO}; hot: top_rate>{HOT_TOP_RATE}; "
                     f"noisy: noise_az>{NOISE_STD}; strong: ratio_az>{STRONG_RATIO}"))
        var("absent_valid_frac", p["absent_vfrac"], dims=("node", "Yc", "Xc"),
            long_name="valid hours while the radar is absent / absent hours")
        var("absent_ratio", p["absent_ratio"], dims=("node", "Yc", "Xc"),
            long_name="wet frequency while radar absent / while present (valid hours)")
        var("footprint", p["footprint"], dims=("node", "Yc", "Xc"),
            long_name="1: area becomes no-data, 2: area becomes 0 mm, when the radar is absent")
        nc.setncatts({
            "title": "Static quality maps of the radar ACRR-1h composite for one network epoch",
            "epoch": k, "first_month": acc.months[0], "last_month": acc.months[-1],
            "n_months": len(acc.months), "n_hours": acc.hours,
            "formats": ";".join(f"{a}:{b}" for a, b in sorted(acc.formats.items())),
            "active_radars": " ".join(c for c, a in p["active"].items() if a),
            "inactive_radars": " ".join(c for c, a in p["active"].items() if not a),
            "scan_has_absent_valid": int(acc.has_valid),
            "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} acrr_norway static",
            "Conventions": "CF-1.8",
        })
    os.replace(tmp, path)
    valid = p["coverage"] >= 0.5
    qc = p["qc_static"]
    stats = {"n_covered": int(valid.sum()),
             "active_radars": " ".join(c for c, a in p["active"].items() if a)}
    for name, bit in (("clutter", QC_CLUTTER), ("spoke", QC_SPOKE), ("blockage", QC_BLOCK),
                      ("hot", QC_HOT), ("noisy", QC_NOISY), ("strong", QC_STRONG)):
        stats[f"n_{name}"] = int(((qc & bit) > 0).sum())
    fp = []
    for j, n in enumerate(acc.nodes):
        n1, n2 = int((p["footprint"][j] == 1).sum()), int((p["footprint"][j] == 2).sum())
        if n1 or n2:
            fp.append(f"{n}:nodata={n1}/zero={n2}")
    stats["footprints"] = " ".join(fp)
    return stats


# ---------------------------------------------------------------------------------
def analyze(out: str) -> int:
    t0 = time.time()
    scans = list_scans(out)
    if not scans:
        log(f"no scan files in {out}/scan")
        return 1
    sdir = os.path.join(out, "static")
    os.makedirs(sdir, exist_ok=True)
    months = [_month_label(p) for p in scans]
    log(f"{len(scans)} monthly scans {months[0]}..{months[-1]}")
    with _open(scans[0]) as g:
        proj4 = g["projection_utm"].getncattr("proj4") if "proj4" in g["projection_utm"].ncattrs() else radars.UTM33
    sites = radars.site_xy(proj4)

    # ---- pass A ---------------------------------------------------------------
    rows, packed = [], []
    for path, label in zip(scans, months):
        with _open(path) as nc:
            n_read = int(nc.n_hours_read)
            nv = nc["n_valid"][:]
            seen = (nv >= SEEN_FRAC * n_read) & (nv > 0)
            cov = (nv >= COV_FRAC * n_read) & (nv > 0)
            top = nc["n_top"][:]
            with np.errstate(invalid="ignore", divide="ignore"):
                hot = int(((top >= 0.05 * nv) & (nv > 0) & (top > 0)).sum())
            rows.append({"month": label, "n_read": n_read,
                         "n_expected": int(nc.n_hours_expected),
                         "formats": getattr(nc, "formats", ""),
                         "n_seen": int(seen.sum()), "n_cov": int(cov.sum()),
                         "n_hot_pix": hot})
        packed.append(np.packbits(seen))
    shape = seen.shape
    npix = seen.size
    packed = np.array(packed)
    onset, end = stable_onsets(packed, npix)
    common = np.unpackbits(np.bitwise_and.reduce(packed, axis=0))[:npix].reshape(shape).astype(bool)
    del packed
    bounds = epoch_boundaries(months, onset, end)
    for i, r in enumerate(rows):
        r["px_start_cov"] = int(onset[i])
        r["px_stop_cov"] = int(end[i])
        r["epoch"] = int(np.searchsorted(bounds, i, side="right") - 1)
    log(f"pass A: {len(bounds)} network epochs starting "
        f"{', '.join(months[b] for b in bounds)}; common region {int(common.sum())} px")

    # ---- pass B ---------------------------------------------------------------
    nodes = io.KNOWN_NODES
    epochs_out, acc, cur = [], None, None
    for row, path in zip(rows, scans):
        if row["epoch"] != cur:
            if acc is not None:
                epochs_out.append(finish_epoch(sdir, cur, acc, scans[0], sites))
            acc, cur = EpochAccumulator(shape, nodes), row["epoch"]
        with _open(path) as nc:
            nv = nc["n_valid"][:]
            seen = (nv >= SEEN_FRAC * row["n_read"]) & (nv > 0)
            acc.add(row["month"], nc, seen)
            Nc = float(nv[common].sum())
            ge = nc["n_ge"]
            for i, thr in enumerate(THRESHOLDS):
                row[f"wet_{thr:g}"] = f"{ge[i, :, :][common].sum() / Nc:.5f}" if Nc else ""
            tot = nc["total"][:][common]
            row["mean_rate"] = f"{np.nansum(tot) / Nc:.5f}" if Nc else ""
            w01 = float(ge[I01, :, :][common].sum())
            row["wet_intensity"] = f"{np.nansum(tot) / w01:.4f}" if w01 else ""
            row["top_rate"] = f"{nc['n_top'][:][common].sum() / Nc:.2e}" if Nc else ""
            for j, n in enumerate(nodes):
                row[f"absent_{n}"] = int(nc["node_absent_hours"][j])
    epochs_out.append(finish_epoch(sdir, cur, acc, scans[0], sites))

    fields = list(rows[0].keys())
    for r in rows[1:]:
        fields += [k for k in r if k not in fields]
    write_csv(os.path.join(sdir, "monthly_summary.csv"), rows, fields)
    write_csv(os.path.join(sdir, "epochs.csv"), epochs_out, list(epochs_out[0].keys()))
    plot_summary(os.path.join(sdir, "monthly_summary.png"), rows, epochs_out)
    for e in epochs_out:
        log("epoch " + ", ".join(f"{k}={v}" for k, v in e.items()))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    log(f"done in {time.time() - t0:.0f}s, peak memory {peak:.0f} MB, output in {sdir}")
    return 0


def finish_epoch(sdir, k, acc, grid_from, sites):
    name = f"epoch_{k:02d}_{acc.months[0]}-{acc.months[-1]}.nc"
    log(f"epoch {k}: {acc.months[0]}..{acc.months[-1]} ({len(acc.months)} months), writing {name}")
    for old in glob.glob(os.path.join(sdir, f"epoch_{k:02d}_*.nc")):
        if os.path.basename(old) != name:
            os.remove(old)
    stats = write_epoch(os.path.join(sdir, name), k, acc, grid_from, sites)
    return {"epoch": k, "first_month": acc.months[0], "last_month": acc.months[-1],
            "n_months": len(acc.months), "n_hours": acc.hours,
            "formats": ";".join(f"{a}:{b}" for a, b in sorted(acc.formats.items())),
            **stats, "file": name}


def write_csv(path, rows, fields):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def plot_summary(path, rows, epochs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        log(f"matplotlib not available ({type(exc).__name__}), no plot")
        return
    t = [dt.datetime.strptime(r["month"], "%Y%m") for r in rows]

    def col(key):
        return [float(r[key]) if r.get(key) not in ("", None) else np.nan for r in rows]

    fig, ax = plt.subplots(6, 1, figsize=(12, 15), sharex=True)
    ax[0].plot(t, col("n_seen"), color="k", label="seen (>=25% of hours)")
    ax[0].plot(t, col("n_cov"), color="0.6", label="covered (>=90%)")
    ax[0].set_ylabel("pixels"); ax[0].legend(fontsize=8)
    ax[1].plot(t, col("px_start_cov"), color="C2", label="start stable coverage")
    ax[1].plot(t, col("px_stop_cov"), color="C3", label="stop stable coverage")
    ax[1].axhline(EPOCH_MIN_PX, color="0.5", lw=0.8, ls=":")
    ax[1].set_yscale("symlog", linthresh=100); ax[1].set_ylim(bottom=0)
    ax[1].set_ylabel("pixels"); ax[1].legend(fontsize=8)
    for thr in (0.1, 0.5, 1.0, 5.0):
        ax[2].plot(t, col(f"wet_{thr:g}"), label=f">= {thr:g} mm/h")
    ax[2].set_yscale("log"); ax[2].set_ylabel("wet-hour freq.\n(common region)")
    ax[2].legend(fontsize=8, ncol=4)
    ax[3].plot(t, col("wet_intensity"), color="C3")
    ax[3].set_ylabel("mean wet intensity\n(mm/h, >= 0.1)")
    ax[4].plot(t, col("n_hot_pix"), color="C4")
    ax[4].set_yscale("symlog", linthresh=10); ax[4].set_ylim(bottom=0); ax[4].set_ylabel("pixels >= 5% hours\nsaturated")
    nn = [n for n in io.KNOWN_NODES if any(r.get(f"absent_{n}") not in (None, "", 0) for r in rows)]
    for n in nn:
        ax[5].plot(t, [float(r.get(f"absent_{n}") or 0) or np.nan for r in rows], ".", ms=3, label=n)
    ax[5].set_ylabel("hours radar absent"); ax[5].legend(fontsize=7, ncol=6)
    for a in ax:
        for e in epochs[1:]:
            a.axvline(dt.datetime.strptime(e["first_month"], "%Y%m"), color="0.4", lw=0.9, ls="--")
        a.grid(alpha=0.3)
    fig.suptitle("Radar ACRR-1h composite: monthly summary (dashed: network epochs)")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log(f"wrote {path}")
