"""Percentile normalisation of window statistics (robust to calibration drift).

Variables (VARS): total (mm), max_1h (mm/h), n_wet_1 (hours >= 1 mm/h).

Step 1  norm-hist --year YYYY
    For every 5x5 km block and every 10-day period (dekad: days 1-10, 11-20, 21-end
    of each month, 36 per year) a histogram of each variable over all valid pixels.
    Continuous variables: class 0 = "dry" (< dry threshold), classes 1..nbins
    log-spaced up to top.  Counts: one class per value 0..nhours.
    -> OUT/norm/hist/acrr_hist_YYYY.nc (uint16 counts_<var>, dims dekad, block, bin_<var>)

Step 2  norm --month YYYY-MM [--exclude-years 2020,2023]
    Reference of each block = sum of the histograms of the same season
    (+-SEASON_DEKADS dekads, cyclic) in +-REF_YEARS years around the window's year,
    excluding the given years, and restricted to the block's *local segment*:
    a network boundary (static/epochs.csv) only cuts the reference in blocks whose
    radar coverage or nearest radar changes across it (e.g. the Stad sector blanked
    in 2026-07 cuts only the blocks of that sector), and a calibration step detected
    for a radar (static/steps.csv, see steps.py) cuts it in the blocks where that
    radar is the nearest one.  Each pixel value x gets
      <var>_pct  position in the reference distribution, in (0, 1)
                 (dry / count classes: middle of the class; within a continuous
                 class: log interpolation)
      <var>_z    standard normal quantile of <var>_pct (SPI-like)
    plus, from total: p_wet_ref (reference share of windows >= 0.2 mm) and n_ref.
    -> OUT/norm/YYYY/MM/acrr_{N}h_norm_YYYYMMDDHH.nc (same grid, CF, lat/lon)

Ranks are unchanged by a multiplicative calibration bias that is stable within the
reference window, and the moving +-3-year window follows slow drift.  Excluded
(test/validation) years never enter any reference.
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import os
import time

import numpy as np

from . import io

BLOCK = 5               # km
REF_YEARS = 3
SEASON_DEKADS = 4
MIN_REF = 300           # minimum reference samples per block
LOCAL_COVER_CHANGE = 0.2   # block coverage fraction change that makes a boundary local-relevant


class Spec:
    def __init__(self, name, kind, dry=None, top=None, nbins=None, nmax=24):
        self.name, self.kind = name, kind
        if kind == "cont":
            self.dry, self.top, self.nbins = dry, top, nbins
            self.edges = np.geomspace(dry, top, nbins + 1)   # class k: edges[k-1] <= x < edges[k]
        else:
            self.dry, self.nbins = 0.5, nmax                 # class = value 0..nmax
            self.edges = None
        self.nclass = self.nbins + 1


def make_specs(nhours: int = 24) -> dict:
    return {
        "total": Spec("total", "cont", dry=0.2, top=500.0, nbins=40),
        "max_1h": Spec("max_1h", "cont", dry=io.LEVEL_MIN * (1 - 1e-3), top=io.LEVEL_MAX * 1.001, nbins=30),
        "n_wet_1": Spec("n_wet_1", "count", nmax=nhours),
    }


VARS = ("total", "max_1h", "n_wet_1")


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


def read_var(nc, name: str) -> np.ndarray:
    """Variable of a daily file as float32 with NaN for missing (incl. uint8 255)."""
    v = nc[name]
    a = np.asarray(v[0])
    if a.dtype == np.uint8:
        out = a.astype(np.float32)
        out[a == 255] = np.nan
        return out
    return a.astype(np.float32)


def classify(x: np.ndarray, spec: Spec) -> np.ndarray:
    """Class index 0..nbins; -1 for missing."""
    c = np.full(x.shape, -1, np.int64)
    ok = np.isfinite(x)
    if spec.kind == "count":
        c[ok] = np.clip(np.rint(x[ok]).astype(np.int64), 0, spec.nbins)
        return c
    c[ok & (x < spec.dry)] = 0
    wet = ok & (x >= spec.dry)
    c[wet] = np.clip(np.searchsorted(spec.edges, x[wet], side="right"), 1, spec.nbins)
    return c


def add_to_hist(hist: np.ndarray, x: np.ndarray, bidx: np.ndarray, spec: Spec):
    """hist: (nblocks, nclass) counts."""
    c = classify(x, spec)
    ok = c >= 0
    flat = bidx[ok] * spec.nclass + c[ok]
    add = np.bincount(flat, minlength=hist.size).reshape(hist.shape)
    np.add(hist, add, out=hist, casting="unsafe")


def percentile(x: np.ndarray, bidx: np.ndarray, ref: np.ndarray, spec: Spec):
    """<var>_pct, reference share of non-dry class, n_ref."""
    n = ref.sum(axis=1).astype(np.float64)
    cum = np.cumsum(ref, axis=1).astype(np.float64)
    c = classify(x, spec)
    ok = c >= 0
    b, ck = bidx[ok], c[ok]
    nb = n[b]
    with np.errstate(invalid="ignore", divide="ignore"):
        before = np.where(ck > 0, cum[b, np.maximum(ck - 1, 0)], 0.0)
        inbin = ref[b, ck].astype(np.float64)
        if spec.kind == "cont":
            xv = x[ok]
            lo = spec.edges[np.maximum(ck - 1, 0)]
            hi = spec.edges[np.minimum(ck, spec.nbins)]
            frac = np.where(ck > 0, np.clip(np.log(np.maximum(xv, spec.dry) / lo) / np.log(hi / lo), 0, 1), 0.5)
        else:
            frac = 0.5
        p = np.clip((before + frac * inbin) / nb, 0.5 / nb, 1 - 0.5 / nb)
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
    specs = make_specs(nhours)
    # windows starting in this year: files ending in it plus early January of the next
    files = daily_files(out, year, nhours) + sorted(glob.glob(
        os.path.join(out, "daily", f"{year + 1:04d}", "01", f"acrr_{nhours}h_{year + 1:04d}010*.nc")))
    if not files:
        log(f"no daily files for {year}")
        return 0
    t0 = time.time()
    hist, bidx = {}, None
    n_days = np.zeros(36, np.int32)
    for f in files:
        with netCDF4.Dataset(f) as nc:
            nc.set_auto_mask(False)
            day = window_day(io.from_sec(int(nc["time_bnds"][0][0])))
            if day.year != year:
                continue
            xs = {v: read_var(nc, v) for v in VARS}
        if bidx is None:
            ny, nx = xs["total"].shape
            nby, nbx = block_shape(ny, nx)
            bidx = block_index(ny, nx)
            hist = {v: np.zeros((36, nby * nbx, specs[v].nclass), np.uint16) for v in VARS}
        k = dekad_of(day)
        for v in VARS:
            add_to_hist(hist[v][k], xs[v], bidx, specs[v])
        n_days[k] += 1
    if bidx is None:
        log(f"no windows starting in {year}")
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as nc:
        nc.createDimension("dekad", 36)
        nc.createDimension("block", nby * nbx)
        for v in VARS:
            s = specs[v]
            nc.createDimension(f"bin_{v}", s.nclass)
            x = nc.createVariable(f"counts_{v}", "u2", ("dekad", "block", f"bin_{v}"), zlib=True,
                                  complevel=4, chunksizes=(1, nby * nbx, s.nclass))
            x[:] = hist[v]
            x.long_name = f"number of pixel windows per class of {v}"
            x.kind = s.kind
            if s.kind == "cont":
                nc.createDimension(f"edge_{v}", s.nbins + 1)
                nc.createVariable(f"edges_{v}", "f4", (f"edge_{v}",))[:] = s.edges
        nc.createVariable("n_days", "i4", ("dekad",))[:] = n_days
        nc.setncatts({"year": year, "block_km": BLOCK, "variables": " ".join(VARS),
                      "ny": int(ny), "nx": int(nx), "nby": int(nby), "nbx": int(nbx),
                      "window_hours": nhours, "n_files": int(n_days.sum()),
                      "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} acrr_norway norm-hist"})
    os.replace(tmp, path)
    log(f"wrote {path}: {int(n_days.sum())} windows, {len(VARS)} variables in {time.time() - t0:.0f}s")
    return 0


# ---------------------------------------------------------------------------------
# local network epochs
# ---------------------------------------------------------------------------------
def load_epochs(out: str) -> list[dict]:
    p = os.path.join(out, "static", "epochs.csv")
    if not os.path.exists(p):
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def epoch_of(yyyymm: str, epochs) -> int:
    if not epochs:
        return -1
    for k, e in enumerate(epochs):
        if e["first_month"] <= yyyymm <= e["last_month"]:
            return k
    return 0 if yyyymm < epochs[0]["first_month"] else len(epochs) - 1


def local_epochs(out: str, epochs: list[dict], ny: int, nx: int) -> np.ndarray | None:
    """(n_epochs, n_blocks) local epoch id: a boundary between two network epochs
    increments the id only in blocks whose coverage fraction changes by more than
    LOCAL_COVER_CHANGE or whose nearest radar (at the block centre) changes."""
    import netCDF4
    if not epochs:
        return None
    nby, nbx = block_shape(ny, nx)
    cy = np.minimum(np.arange(nby) * BLOCK + BLOCK // 2, ny - 1)
    cx = np.minimum(np.arange(nbx) * BLOCK + BLOCK // 2, nx - 1)
    bidx = block_index(ny, nx)
    cover, code = [], []
    for e in epochs:
        p = os.path.join(out, "static", e["file"])
        with netCDF4.Dataset(p) as nc:
            nc.set_auto_mask(False)
            cov = (nc["coverage"][:] >= 0.5).astype(np.float64)
            near = nc["nearest_radar"][:]
            names = str(getattr(nc["nearest_radar"], "radars", "")).split()
        frac = np.bincount(bidx.ravel(), weights=cov.ravel(), minlength=nby * nbx) / \
            np.bincount(bidx.ravel(), minlength=nby * nbx)
        cover.append(frac)
        cent = near[np.ix_(cy, cx)].ravel()
        code.append(np.array([names[i] if 0 <= i < len(names) else "" for i in cent], dtype=object))
    lid = np.zeros((len(epochs), nby * nbx), np.int16)
    for e in range(1, len(epochs)):
        changed = (np.abs(cover[e] - cover[e - 1]) > LOCAL_COVER_CHANGE) | \
                  ((code[e] != code[e - 1]) & (cover[e] > 0.5) & (cover[e - 1] > 0.5))
        lid[e] = lid[e - 1] + changed
    return lid


class LocalIds:
    """Local segment id per month and block (epochs + detected steps)."""

    def __init__(self, months: list[str], ids: np.ndarray):
        self.months, self.ids = months, ids
        self.index = {m: i for i, m in enumerate(months)}

    def of(self, yyyymm: str) -> np.ndarray:
        if yyyymm in self.index:
            return self.ids[self.index[yyyymm]]
        return self.ids[0] if yyyymm < self.months[0] else self.ids[-1]


def _month_range(first: str, last: str) -> list[str]:
    y, m = int(first[:4]), int(first[4:])
    out = []
    while f"{y:04d}{m:02d}" <= last:
        out.append(f"{y:04d}{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def block_radar(xc, yc, ny: int, nx: int) -> np.ndarray:
    """Code of the nearest radar (all known sites, within range) at each block centre."""
    from . import radars
    nby, nbx = block_shape(ny, nx)
    cy = np.minimum(np.arange(nby) * BLOCK + BLOCK // 2, ny - 1)
    cx = np.minimum(np.arange(nbx) * BLOCK + BLOCK // 2, nx - 1)
    sites = radars.site_xy()
    idx, _, _, _ = radars.nearest_radar(np.asarray(xc)[cx], np.asarray(yc)[cy], sites)
    codes = np.array(list(sites) + [""], dtype=object)
    return codes[idx.ravel()]


def local_ids(out: str, epochs: list[dict], ny: int, nx: int, xc=None, yc=None,
              steps: dict | None = None) -> LocalIds | None:
    if not epochs:
        return None
    from . import steps as steps_mod
    lid_e = local_epochs(out, epochs, ny, nx)
    months = _month_range(epochs[0]["first_month"], epochs[-1]["last_month"])
    steps = steps_mod.load_steps(out) if steps is None else steps
    zone = block_radar(xc, yc, ny, nx) if (steps and xc is not None) else None
    inc = np.zeros(lid_e.shape[1], np.int32)
    ids = np.zeros((len(months), lid_e.shape[1]), np.int32)
    for i, m in enumerate(months):
        if zone is not None:
            for code, ms in steps.items():
                if m in ms:
                    inc += zone == code
        ids[i] = lid_e[epoch_of(m, epochs)].astype(np.int32) * 1000 + inc
    return LocalIds(months, ids)


# ---------------------------------------------------------------------------------
# step 2
# ---------------------------------------------------------------------------------
def reference(out: str, var: str, year: int, dekad: int, epochs, lid, exclude: set[int], cache: dict):
    """Summed counts (nblocks, nclass) of `var` and the list of (year, dekad) used."""
    import netCDF4
    m_t = f"{year:04d}{dekad // 3 + 1:02d}"
    lid_t = lid.of(m_t) if lid is not None else None
    ref, used = None, []
    for y in range(year - REF_YEARS, year + REF_YEARS + 1):
        if y in exclude:
            continue
        p = hist_path(out, y)
        if not os.path.exists(p):
            continue
        for dk in range(dekad - SEASON_DEKADS, dekad + SEASON_DEKADS + 1):
            k = dk % 36
            key = (var, y, k)
            if key not in cache:
                with netCDF4.Dataset(p) as nc:
                    nc.set_auto_mask(False)
                    cache[key] = None if int(nc["n_days"][k]) == 0 else \
                        np.asarray(nc[f"counts_{var}"][k], np.uint16)
            h = cache[key]
            if h is None:
                continue
            if lid is not None:
                same = lid.of(f"{y:04d}{k // 3 + 1:02d}") == lid_t
                if not same.any():
                    continue
                h = np.where(same[:, None], h, 0)
            ref = h.astype(np.int32) if ref is None else ref + h
            used.append((y, k))
    return ref, used


def _norm_path(out, year, month, nhours, label):
    return os.path.join(out, "norm", f"{year:04d}", f"{month:02d}", f"acrr_{nhours}h_norm_{label}.nc")


def _create(path, src, nhours):
    """New output file with coordinates copied from the daily file `src`."""
    import netCDF4
    kw = dict(zlib=True, complevel=4, shuffle=True)
    with netCDF4.Dataset(src) as s:
        s.set_auto_mask(False)
        ny, nx = s.dimensions["Yc"].size, s.dimensions["Xc"].size
        with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
            nc.createDimension("time", 1)
            nc.createDimension("nv", 2)
            nc.createDimension("Yc", ny)
            nc.createDimension("Xc", nx)
            v = nc.createVariable("time", "i8", ("time",)); v[:] = s["time"][:]
            v.setncatts({"units": "seconds since 1970-01-01 00:00:00", "standard_name": "time",
                         "calendar": "standard", "axis": "T", "bounds": "time_bnds",
                         "long_name": "end of the window"})
            nc.createVariable("time_bnds", "i8", ("time", "nv"))[:] = s["time_bnds"][:]
            v = nc.createVariable("Xc", "f4", ("Xc",)); v[:] = s["Xc"][:]
            v.setncatts({"axis": "X", "standard_name": "projection_x_coordinate", "units": "m"})
            v = nc.createVariable("Yc", "f4", ("Yc",)); v[:] = s["Yc"][:]
            v.setncatts({"axis": "Y", "standard_name": "projection_y_coordinate", "units": "m"})
            p = s["projection_utm"]
            nc.createVariable("projection_utm", "i4").setncatts({a: p.getncattr(a) for a in p.ncattrs()})
            for name, un in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
                v = nc.createVariable(name, "f4", ("Yc", "Xc"), least_significant_digit=4, **kw)
                v[:] = s[name][:]
                v.setncatts({"standard_name": name, "units": un})
            nc.setncatts({"title": "Radar ACRR-1h composite: percentile-normalised window statistics",
                          "source_file": os.path.basename(src), "Conventions": "CF-1.8"})


def _add(path, name, data, attrs, digits):
    import netCDF4
    with netCDF4.Dataset(path, "a") as nc:
        v = nc.createVariable(name, "f4", ("time", "Yc", "Xc"), fill_value=np.float32(np.nan),
                              least_significant_digit=digits, zlib=True, complevel=4, shuffle=True)
        v[0] = data
        v.grid_mapping = "projection_utm"
        v.coordinates = "latitude longitude"
        v.setncatts(attrs)


def normalise_month(year: int, month: int, out: str, exclude: set[int], nhours: int = 24,
                    overwrite: bool = False) -> int:
    import netCDF4
    from scipy.special import ndtri
    specs = make_specs(nhours)
    files = sorted(glob.glob(os.path.join(out, "daily", f"{year:04d}", f"{month:02d}", f"acrr_{nhours}h_*.nc")))
    if not files:
        log(f"no daily files for {year}-{month:02d}")
        return 0
    todo = []
    for f in files:
        label = os.path.basename(f).split("_")[-1][:-3]
        op = _norm_path(out, year, month, nhours, label)
        if os.path.exists(op) and not overwrite:
            continue
        todo.append((f, op))
    if not todo:
        log(f"{year}-{month:02d}: all windows exist")
        return 0
    # all histogram files must be in the current format (written by the same version)
    for y in range(year - REF_YEARS, year + REF_YEARS + 1):
        hp = hist_path(out, y)
        if os.path.exists(hp):
            with netCDF4.Dataset(hp) as nc:
                missing = [v for v in VARS if f"counts_{v}" not in nc.variables]
            if missing:
                log(f"ERROR: {hp} has no counts for {missing} (old format or still being written): "
                    f"re-run norm-hist --year {y} --overwrite first")
                return 1
    epochs = load_epochs(out)
    if not epochs:
        log("WARNING: no static/epochs.csv: references not restricted to network epochs")
    t0 = time.time()
    with netCDF4.Dataset(todo[0][0]) as nc:
        ny, nx = nc.dimensions["Yc"].size, nc.dimensions["Xc"].size
        xc, yc = np.asarray(nc["Xc"][:]), np.asarray(nc["Yc"][:])
    bidx = block_index(ny, nx)
    lid = local_ids(out, epochs, ny, nx, xc, yc)
    days, used_years = {}, {}
    for f, op in todo:
        os.makedirs(os.path.dirname(op), exist_ok=True)
        _create(op + ".tmp", f, nhours)
        with netCDF4.Dataset(f) as nc:
            nc.set_auto_mask(False)
            days[f] = window_day(io.from_sec(int(nc["time_bnds"][0][0])))
    for var in VARS:                            # one variable at a time: bounded memory
        spec, cache, refs = specs[var], {}, {}
        for f, op in todo:
            day = days[f]
            k = dekad_of(day)
            if (day.year, k) not in refs:
                refs[(day.year, k)] = reference(out, var, day.year, k, epochs, lid, exclude, cache)
            ref, used = refs[(day.year, k)]
            if ref is None:
                log(f"no reference for {var} {os.path.basename(f)}")
                continue
            with netCDF4.Dataset(f) as nc:
                nc.set_auto_mask(False)
                x = read_var(nc, var)
            pct, pwet, nref = percentile(x, bidx, ref, spec)
            with np.errstate(invalid="ignore"):
                z = ndtri(pct.astype(np.float64)).astype(np.float32)
            _add(op + ".tmp", f"{var}_pct", pct,
                 dict(long_name=f"percentile of {var} in the reference distribution",
                      comment="dry / count classes: middle of the class"), 3)
            _add(op + ".tmp", f"{var}_z", z,
                 dict(long_name=f"standard normal quantile of {var}_pct (SPI-like)"), 2)
            if var == "total":
                _add(op + ".tmp", "p_wet_ref", pwet,
                     dict(long_name=f"reference share of windows with total >= {spec.dry} mm (5 km block)"), 3)
                _add(op + ".tmp", "n_ref", nref.astype(np.float32),
                     dict(long_name="number of reference samples of total (5 km block)"), 0)
                used_years[f] = sorted({u[0] for u in used})
        del cache, refs
    for f, op in todo:
        with netCDF4.Dataset(op + ".tmp", "a") as nc:
            nc.setncatts({
                "variables_normalised": " ".join(VARS),
                "reference_years": " ".join(map(str, used_years.get(f, []))),
                "excluded_years": " ".join(map(str, sorted(exclude))),
                "ref_years_half_window": REF_YEARS, "season_half_window_dekads": SEASON_DEKADS,
                "block_km": BLOCK, "min_ref_samples": MIN_REF,
                "network_epoch": epoch_of(f"{days[f]:%Y%m}", epochs),
                "local_segments": int(lid is not None),
                "calibration_steps_used": int(os.path.exists(os.path.join(out, "static", "steps.csv"))),
                "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} acrr_norway norm"})
        os.replace(op + ".tmp", op)
    log(f"{year}-{month:02d}: {len(todo)} windows normalised ({', '.join(VARS)}) in {time.time() - t0:.0f}s "
        f"(excluded years: {sorted(exclude) or 'none'})")
    return 0
