"""Percentile normalisation of the daily totals (robust to calibration drift).

Step 1  norm-hist --year YYYY
    For every 5x5 km block and every 10-day period (dekad: days 1-10, 11-20, 21-end
    of each month, 36 per year) a histogram of the window totals of all valid pixels:
    class 0 = dry (< DRY mm), classes 1..NBINS = log-spaced from DRY to TOP mm.
    -> OUT/norm/hist/acrr_hist_YYYY.nc  (uint16 counts, dims dekad, by, bx, bin)

Step 2  norm --month YYYY-MM [--exclude-years 2020,2023]
    For every window in the month, the reference of each block is the sum of the
    histograms of the same season (+-SEASON_DEKADS dekads, cyclic) in +-REF_YEARS
    years around the window's year, restricted to dekads in the same network epoch
    (static/epochs.csv) and excluding the given years.  Each pixel total x gets
      total_pct  = F(x): position in the reference distribution, in (0, 1)
                   (dry: half of the dry share; within a class: log interpolation)
      total_z    = standard normal quantile of total_pct (SPI-like)
      p_wet_ref  = reference share of wet days (>= DRY mm) of the block
      n_ref      = number of reference samples of the block
    -> OUT/norm/YYYY/MM/acrr_{N}h_norm_YYYYMMDDHH.nc (same grid, CF, lat/lon)

Ranks are unchanged by a multiplicative calibration bias that is stable within the
reference window, and the moving +-3-year window follows slow drift.  Excluded
(test/validation) years never enter any reference; their own days are normalised
with references from the other years.
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import time

import numpy as np

from . import io

BLOCK = 5               # km
DRY = 0.2               # mm per window
TOP = 500.0             # mm per window (values above go into the last class)
NBINS = 40
EDGES = np.geomspace(DRY, TOP, NBINS + 1)          # class k (1..NBINS): EDGES[k-1] <= x < EDGES[k]
REF_YEARS = 3
SEASON_DEKADS = 4
MIN_REF = 300           # minimum reference samples per block


def log(msg: str) -> None:
    print(f"{dt.datetime.now(dt.timezone.utc):%H:%M:%S} {msg}", flush=True)


def dekad_of(day: dt.date) -> int:
    return (day.month - 1) * 3 + min((day.day - 1) // 10, 2)


def window_day(start: dt.datetime) -> dt.date:
    """Day a window belongs to: the date of its start (06-06 UTC -> the first day)."""
    return start.date()


def block_shape(ny: int, nx: int) -> tuple[int, int]:
    return (ny + BLOCK - 1) // BLOCK, (nx + BLOCK - 1) // BLOCK


def block_index(ny: int, nx: int) -> np.ndarray:
    by = np.arange(ny) // BLOCK
    bx = np.arange(nx) // BLOCK
    nbx = (nx + BLOCK - 1) // BLOCK
    return (by[:, None] * nbx + bx[None, :]).astype(np.int64)


def classify(x: np.ndarray) -> np.ndarray:
    """Class 0 (dry) .. NBINS; -1 for missing."""
    c = np.full(x.shape, -1, np.int64)
    ok = np.isfinite(x)
    c[ok & (x < DRY)] = 0
    wet = ok & (x >= DRY)
    c[wet] = np.clip(np.searchsorted(EDGES, x[wet], side="right"), 1, NBINS)
    return c


def add_to_hist(hist: np.ndarray, x: np.ndarray, bidx: np.ndarray):
    """hist: (nblocks, NBINS+1) counts, x: (ny, nx) totals."""
    c = classify(x)
    ok = c >= 0
    flat = bidx[ok] * (NBINS + 1) + c[ok]
    add = np.bincount(flat, minlength=hist.size).reshape(hist.shape)
    np.add(hist, add, out=hist, casting="unsafe")


def percentile(x: np.ndarray, bidx: np.ndarray, ref: np.ndarray):
    """total_pct, p_wet_ref, n_ref for totals x given block reference counts ref."""
    n = ref.sum(axis=1).astype(np.float64)                 # (nblocks,)
    cum = np.cumsum(ref, axis=1).astype(np.float64)        # counts up to and incl. class k
    c = classify(x)
    ok = c >= 0
    b = bidx[ok]
    ck = c[ok]
    nb = n[b]
    with np.errstate(invalid="ignore", divide="ignore"):
        before = np.where(ck > 0, cum[b, np.maximum(ck - 1, 0)], 0.0)
        inbin = ref[b, ck].astype(np.float64)
        xv = x[ok]
        lo = np.where(ck > 0, EDGES[np.maximum(ck - 1, 0)], 0.0)
        hi = np.where(ck > 0, EDGES[np.minimum(ck, NBINS)], DRY)
        frac = np.where(ck > 0,
                        np.clip(np.log(np.maximum(xv, DRY) / lo) / np.log(hi / lo), 0, 1),
                        0.5)                                # dry: middle of the dry share
        p = (before + frac * inbin) / nb
        # keep strictly inside (0, 1): half a sample from the ends
        p = np.clip(p, 0.5 / nb, 1 - 0.5 / nb)
    pct = np.full(x.shape, np.nan, np.float32)
    pct[ok] = np.where(nb >= MIN_REF, p, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        pwet = np.where(n >= MIN_REF, 1 - ref[:, 0] / n, np.nan)
    return pct, pwet[bidx].astype(np.float32), n[bidx]


# ---------------------------------------------------------------------------------
# step 1
# ---------------------------------------------------------------------------------
def hist_path(out: str, year: int) -> str:
    return os.path.join(out, "norm", "hist", f"acrr_hist_{year:04d}.nc")


def daily_files(out: str, year: int, nhours: int = 24) -> list[str]:
    return sorted(glob.glob(os.path.join(out, "daily", f"{year:04d}", "*", f"acrr_{nhours}h_*.nc")))


def build_hist(year: int, out: str, nhours: int = 24, overwrite: bool = False) -> int:
    import netCDF4
    path = hist_path(out, year)
    if os.path.exists(path) and not overwrite:
        log(f"exists, skipping {path}")
        return 0
    # windows starting in this year: files ending in it plus early January of the next
    files = daily_files(out, year, nhours) + sorted(glob.glob(
        os.path.join(out, "daily", f"{year + 1:04d}", "01", f"acrr_{nhours}h_{year + 1:04d}010*.nc")))
    if not files:
        log(f"no daily files for {year}")
        return 0
    t0 = time.time()
    hist = bidx = None
    n_days = np.zeros(36, np.int32)
    for f in files:
        with netCDF4.Dataset(f) as nc:
            nc.set_auto_mask(False)
            day = window_day(io.from_sec(int(nc["time_bnds"][0][0])))
            if day.year != year:
                continue
            x = np.asarray(nc["total"][0], np.float32)
            if hist is None:
                ny, nx = x.shape
                nby, nbx = block_shape(ny, nx)
                bidx = block_index(ny, nx)
                hist = np.zeros((36, nby * nbx, NBINS + 1), np.uint16)
        k = dekad_of(day)
        add_to_hist(hist[k], x, bidx)
        n_days[k] += 1
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as nc:
        nc.createDimension("dekad", 36)
        nc.createDimension("block", hist.shape[1])
        nc.createDimension("bin", NBINS + 1)
        nc.createDimension("edge", NBINS + 1)
        v = nc.createVariable("counts", "u2", ("dekad", "block", "bin"), zlib=True, complevel=4,
                              chunksizes=(1, hist.shape[1], NBINS + 1))
        v[:] = hist
        v.long_name = "number of pixel windows per class (0: dry)"
        nc.createVariable("edges", "f4", ("edge",))[:] = EDGES
        nc.createVariable("n_days", "i4", ("dekad",))[:] = n_days
        nc.setncatts({"year": year, "block_km": BLOCK, "dry_mm": DRY, "nbins": NBINS,
                      "ny": int(ny), "nx": int(nx), "nby": int(nby), "nbx": int(nbx),
                      "window_hours": nhours, "n_files": int(n_days.sum()),
                      "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} acrr_norway norm-hist"})
    os.replace(tmp, path)
    log(f"wrote {path}: {int(n_days.sum())} windows in {time.time() - t0:.0f}s")
    return 0


# ---------------------------------------------------------------------------------
# step 2
# ---------------------------------------------------------------------------------
def load_epochs(out: str) -> list[tuple[str, str]]:
    import csv
    p = os.path.join(out, "static", "epochs.csv")
    if not os.path.exists(p):
        return []
    with open(p, newline="") as fh:
        return [(r["first_month"], r["last_month"]) for r in csv.DictReader(fh)]


def epoch_of(yyyymm: str, epochs) -> int:
    for k, (a, b) in enumerate(epochs):
        if a <= yyyymm <= b:
            return k
    return -1 if not epochs else (0 if yyyymm < epochs[0][0] else len(epochs) - 1)


def reference(out: str, year: int, dekad: int, epochs, exclude: set[int], cache: dict):
    """Summed counts (nblocks, NBINS+1) and the list of (year, dekad) used."""
    import netCDF4
    target_epoch = epoch_of(f"{year:04d}{dekad // 3 + 1:02d}", epochs)
    ref, used = None, []
    for y in range(year - REF_YEARS, year + REF_YEARS + 1):
        if y in exclude:
            continue
        p = hist_path(out, y)
        if not os.path.exists(p):
            continue
        for dk in range(dekad - SEASON_DEKADS, dekad + SEASON_DEKADS + 1):
            k = dk % 36
            if epoch_of(f"{y:04d}{k // 3 + 1:02d}", epochs) != target_epoch:
                continue
            key = (y, k)
            if key not in cache:
                with netCDF4.Dataset(p) as nc:
                    nc.set_auto_mask(False)
                    if int(nc["n_days"][k]) == 0:
                        cache[key] = None
                    else:
                        cache[key] = np.asarray(nc["counts"][k], np.uint16)
            h = cache[key]
            if h is None:
                continue
            ref = h.astype(np.int32) if ref is None else ref + h
            used.append(key)
    return ref, used


def normalise_month(year: int, month: int, out: str, exclude: set[int], nhours: int = 24,
                    overwrite: bool = False) -> int:
    import netCDF4
    from scipy.special import ndtri
    files = sorted(glob.glob(os.path.join(out, "daily", f"{year:04d}", f"{month:02d}", f"acrr_{nhours}h_*.nc")))
    if not files:
        log(f"no daily files for {year}-{month:02d}")
        return 0
    epochs = load_epochs(out)
    if not epochs:
        log("WARNING: no static/epochs.csv: references not restricted to network epochs")
    t0 = time.time()
    cache, refs = {}, {}
    n_done = 0
    for f in files:
        end_label = os.path.basename(f).split("_")[-1][:-3]
        op = os.path.join(out, "norm", f"{year:04d}", f"{month:02d}",
                          f"acrr_{nhours}h_norm_{end_label}.nc")
        if os.path.exists(op) and not overwrite:
            continue
        with netCDF4.Dataset(f) as nc:
            nc.set_auto_mask(False)
            x = np.asarray(nc["total"][0], np.float32)
            tvals = (int(nc["time"][0]), [int(v) for v in nc["time_bnds"][0]])
            xc, yc = nc["Xc"][:], nc["Yc"][:]
            proj = {a: nc["projection_utm"].getncattr(a) for a in nc["projection_utm"].ncattrs()}
            lat, lon = nc["latitude"][:], nc["longitude"][:]
        day = window_day(io.from_sec(tvals[1][0]))
        k = dekad_of(day)
        if (day.year, k) not in refs:
            # drop cached histograms far from this dekad
            for key in [key for key in cache if abs(((key[1] - k + 18) % 36) - 18) > SEASON_DEKADS + 3]:
                del cache[key]
            refs[(day.year, k)] = reference(out, day.year, k, epochs, exclude, cache)
        ref, used = refs[(day.year, k)]
        if ref is None:
            log(f"no reference for {end_label}")
            continue
        ny, nx = x.shape
        bidx = block_index(ny, nx)
        pct, pwet, nref = percentile(x, bidx, ref)
        with np.errstate(invalid="ignore"):
            z = ndtri(pct.astype(np.float64)).astype(np.float32)
        fields = {
            "total_pct": (pct, dict(long_name="percentile of the window total in the reference distribution",
                                    comment="dry windows: middle of the dry share")),
            "total_z": (z, dict(long_name="standard normal quantile of total_pct (SPI-like)")),
            "p_wet_ref": (pwet, dict(long_name=f"reference share of windows with total >= {DRY} mm (5 km block)")),
            "n_ref": (nref.astype(np.float32), dict(long_name="number of reference samples (5 km block)")),
        }
        os.makedirs(os.path.dirname(op), exist_ok=True)
        tmp = op + ".tmp"
        kw = dict(zlib=True, complevel=4, shuffle=True)
        digits = {"total_pct": 3, "total_z": 2, "p_wet_ref": 3, "n_ref": 0}
        with netCDF4.Dataset(tmp, "w", format="NETCDF4") as nc:
            nc.createDimension("time", 1)
            nc.createDimension("nv", 2)
            nc.createDimension("Yc", ny)
            nc.createDimension("Xc", nx)
            v = nc.createVariable("time", "i8", ("time",)); v[:] = [tvals[0]]
            v.setncatts({"units": "seconds since 1970-01-01 00:00:00", "standard_name": "time",
                         "calendar": "standard", "axis": "T", "bounds": "time_bnds",
                         "long_name": "end of the window"})
            nc.createVariable("time_bnds", "i8", ("time", "nv"))[:] = [tvals[1]]
            v = nc.createVariable("Xc", "f4", ("Xc",)); v[:] = xc
            v.setncatts({"axis": "X", "standard_name": "projection_x_coordinate", "units": "m"})
            v = nc.createVariable("Yc", "f4", ("Yc",)); v[:] = yc
            v.setncatts({"axis": "Y", "standard_name": "projection_y_coordinate", "units": "m"})
            nc.createVariable("projection_utm", "i4").setncatts(proj)
            for name, data, un in (("latitude", lat, "degrees_north"), ("longitude", lon, "degrees_east")):
                v = nc.createVariable(name, "f4", ("Yc", "Xc"), least_significant_digit=4, **kw)
                v[:] = data
                v.setncatts({"standard_name": name, "units": un})
            for name, (data, attrs) in fields.items():
                v = nc.createVariable(name, "f4", ("time", "Yc", "Xc"), fill_value=np.float32(np.nan),
                                      least_significant_digit=digits[name], **kw)
                v[0] = data
                v.grid_mapping = "projection_utm"
                v.coordinates = "latitude longitude"
                v.setncatts(attrs)
            yrs = sorted({u[0] for u in used})
            nc.setncatts({
                "title": "Radar ACRR-1h composite: percentile-normalised window totals",
                "source_file": os.path.basename(f),
                "reference_years": " ".join(map(str, yrs)),
                "reference_dekads": len(used),
                "excluded_years": " ".join(map(str, sorted(exclude))),
                "ref_years_half_window": REF_YEARS, "season_half_window_dekads": SEASON_DEKADS,
                "block_km": BLOCK, "dry_mm": DRY, "min_ref_samples": MIN_REF,
                "network_epoch": epoch_of(f"{day:%Y%m}", epochs),
                "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} acrr_norway norm",
                "Conventions": "CF-1.8"})
        os.replace(tmp, op)
        n_done += 1
    log(f"{year}-{month:02d}: {n_done} windows normalised in {time.time() - t0:.0f}s "
        f"(excluded years: {sorted(exclude) or 'none'})")
    return 0
