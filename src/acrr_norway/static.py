"""Analysis of the monthly scans (pass 2): coverage epochs, radar footprints and
static quality maps.

Pass A (all months): coverage mask per month (pixel covered in >= COV_FRAC of the
hours read).  A new *coverage epoch* starts when the mask differs from the mask at
the start of the current epoch in more than EPOCH_DIFF_PX pixels.

Pass B (all months): monthly domain statistics over the *common region* (pixels
covered in every month) -> monthly_summary.csv / .png: a quick look at
non-stationarity (wet frequency at several thresholds, mean intensity, saturation).
Per epoch, per-pixel sums are accumulated and written to one netCDF per epoch:

  coverage            fraction of the epoch's months in which the pixel is covered
  freq_ge_0.1 / 1     wet-hour frequency (>= 0.1, >= 1 mm/h)
  mean_rate           mean hourly value (mm/h) over valid hours
  ratio_0.1           freq_ge_0.1 / neighbourhood median (clutter >> 1, blockage << 1)
  top_rate            fraction of hours at the 47.62 mm/h saturation level
  flag_clutter, flag_blockage, flag_hot   suggested static flags
  absent_hours(node)  hours with the radar missing from the node list
  absent_ratio(node)  wet frequency while the radar is absent / while present
  footprint(node)     pixels where precipitation (almost) disappears when the radar
                      is absent: area seen only by that radar

Outputs: OUT/static/monthly_summary.csv, monthly_summary.png (if matplotlib),
         epochs.csv, epoch_NN_YYYYMM-YYYYMM.nc
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import os
import resource
import time

import numpy as np

from . import io
from .scan import THRESHOLDS

COV_FRAC = 0.9            # pixel covered in a month if valid in >= 90% of hours read
EPOCH_DIFF_PX = 2000      # coverage change (pixels) that starts a new epoch
MEDIAN_WINDOW = 21        # km, neighbourhood for clutter/blockage ratios (sampled every 2 km)
CLUTTER_RATIO = 2.5       # freq / neighbourhood median above this -> clutter
CLUTTER_MIN_EXCESS = 0.02
BLOCK_RATIO = 0.4         # below this -> blockage / shadow
BLOCK_MIN_MEDIAN = 0.02
HOT_TOP_RATE = 1e-3       # fraction of hours at saturation -> hot pixel
FOOT_MIN_HOURS = 168      # radar absent at least one week in the epoch
FOOT_RATIO = 0.25         # wet freq while absent / present below this -> footprint
FOOT_MIN_FREQ = 0.01      # minimum wet frequency while present
FOOT_MIN_SIZE = 50        # pixels, smallest footprint component kept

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


def coverage_mask(n_valid: np.ndarray, n_read: int) -> np.ndarray:
    return (n_valid >= COV_FRAC * n_read) & (n_valid > 0)


def popcount(packed: np.ndarray) -> int:
    return int(np.unpackbits(packed).sum())


# ---------------------------------------------------------------------------------
def neighbourhood_median(field: np.ndarray, valid: np.ndarray,
                         window: int = MEDIAN_WINDOW) -> np.ndarray:
    """Median over a window x window km neighbourhood sampled every 2 km.

    Pixels outside `valid` are first filled with the nearest valid value so that
    the coverage edge does not bias the median.
    """
    from scipy import ndimage
    if not valid.any():
        return np.full(field.shape, np.nan, np.float32)
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = field[tuple(idx)].astype(np.float32)
    fp = np.zeros((window, window), bool)
    fp[::2, ::2] = True
    med = ndimage.median_filter(filled, footprint=fp, mode="nearest")
    return np.where(valid, med, np.nan).astype(np.float32)


def clean_mask(mask: np.ndarray, min_size: int = FOOT_MIN_SIZE) -> np.ndarray:
    """Morphological opening + removal of small components."""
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
class EpochAccumulator:
    def __init__(self, shape, nodes):
        self.shape, self.nodes = shape, nodes
        self.months = []
        self.n_cov_months = np.zeros(shape, np.uint16)
        self.N = np.zeros(shape, np.uint32)
        self.W01 = np.zeros(shape, np.uint32)
        self.W1 = np.zeros(shape, np.uint32)
        self.tot = np.zeros(shape, np.float64)
        self.top = np.zeros(shape, np.uint32)
        self.A = np.zeros((len(nodes),) + shape, np.uint32)
        self.H = np.zeros(len(nodes), np.int64)
        self.hours = 0
        self.formats = {}

    def add(self, label, nc, cov):
        self.months.append(label)
        self.n_cov_months += cov
        self.N += nc["n_valid"][:]
        ge = nc["n_ge"]
        self.W01 += ge[I01, :, :]
        self.W1 += ge[I1, :, :]
        t = nc["total"][:]
        self.tot += np.where(np.isnan(t), 0.0, t)
        self.top += nc["n_top"][:]
        self.hours += int(nc.n_hours_read)
        for j in range(len(self.nodes)):
            h = int(nc["node_absent_hours"][j])
            if h:
                self.H[j] += h
                self.A[j] += nc["node_absent_wet"][j, :, :]
        for item in str(getattr(nc, "formats", "")).split(";"):
            if ":" in item:
                k, v = item.split(":")
                self.formats[k] = self.formats.get(k, 0) + int(v)

    def products(self) -> dict:
        nm = max(len(self.months), 1)
        coverage = (self.n_cov_months / nm).astype(np.float32)
        valid = coverage >= COV_FRAC
        N = self.N.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            f01 = np.where(valid, self.W01 / N, np.nan).astype(np.float32)
            f1 = np.where(valid, self.W1 / N, np.nan).astype(np.float32)
            mean_rate = np.where(valid, self.tot / N, np.nan).astype(np.float32)
            top_rate = np.where(valid, self.top / N, np.nan).astype(np.float32)
        med = neighbourhood_median(np.nan_to_num(f01), valid)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(valid & (med > 0), f01 / med, np.nan).astype(np.float32)
        flag_clutter = valid & (ratio > CLUTTER_RATIO) & (f01 - med > CLUTTER_MIN_EXCESS)
        flag_block = valid & (ratio < BLOCK_RATIO) & (med > BLOCK_MIN_MEDIAN)
        flag_hot = valid & (top_rate > HOT_TOP_RATE)

        nn = len(self.nodes)
        absent_ratio = np.full((nn,) + self.shape, np.nan, np.float32)
        footprint = np.zeros((nn,) + self.shape, np.uint8)
        for j in range(nn):
            H = self.H[j]
            if H < FOOT_MIN_HOURS or H >= self.hours:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                f_abs = self.A[j] / H
                f_pres = (self.W01.astype(np.float64) - self.A[j]) / (N - H)
                r = np.where(valid & (f_pres >= FOOT_MIN_FREQ), f_abs / f_pres, np.nan)
            absent_ratio[j] = r
            footprint[j] = clean_mask(np.nan_to_num(r, nan=1.0) < FOOT_RATIO)
        return dict(coverage=coverage, freq_ge_01=f01, freq_ge_1=f1, mean_rate=mean_rate,
                    median_01=med, ratio_01=ratio, top_rate=top_rate,
                    flag_clutter=flag_clutter.astype(np.uint8),
                    flag_blockage=flag_block.astype(np.uint8),
                    flag_hot=flag_hot.astype(np.uint8),
                    absent_ratio=absent_ratio, footprint=footprint)


def write_epoch(path, k, acc: EpochAccumulator, grid_from: str):
    import netCDF4
    p = acc.products()
    with _open(grid_from) as g:
        xc, yc = g["Xc"][:], g["Yc"][:]
        proj = {a: g["projection_utm"].getncattr(a) for a in g["projection_utm"].ncattrs()}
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
            dtype = "u1" if data.dtype == np.uint8 else "f4"
            fill = None if dtype == "u1" else np.float32(np.nan)
            x = nc.createVariable(name, dtype, dims, fill_value=fill, **kw)
            x[:] = data
            x.grid_mapping = "projection_utm"
            x.setncatts(attrs)

        var("coverage", p["coverage"], long_name="fraction of months with coverage")
        var("freq_ge_0.1", p["freq_ge_01"], long_name="fraction of valid hours >= 0.1 mm/h")
        var("freq_ge_1", p["freq_ge_1"], long_name="fraction of valid hours >= 1 mm/h")
        var("mean_rate", p["mean_rate"], units="mm/h", long_name="mean hourly value")
        var("median_0.1", p["median_01"], long_name=f"neighbourhood median of freq_ge_0.1 ({MEDIAN_WINDOW} km)")
        var("ratio_0.1", p["ratio_01"], long_name="freq_ge_0.1 / neighbourhood median")
        var("top_rate", p["top_rate"], long_name="fraction of valid hours at saturation level")
        var("flag_clutter", p["flag_clutter"], long_name=f"ratio_0.1 > {CLUTTER_RATIO}")
        var("flag_blockage", p["flag_blockage"], long_name=f"ratio_0.1 < {BLOCK_RATIO}")
        var("flag_hot", p["flag_hot"], long_name=f"top_rate > {HOT_TOP_RATE}")
        var("absent_ratio", p["absent_ratio"], dims=("node", "Yc", "Xc"),
            long_name="wet frequency while radar absent / while present")
        var("footprint", p["footprint"], dims=("node", "Yc", "Xc"),
            long_name=f"absent_ratio < {FOOT_RATIO}: area seen only by this radar")
        nc.setncatts({
            "title": "Static quality maps of the radar ACRR-1h composite for one coverage epoch",
            "epoch": k, "first_month": acc.months[0], "last_month": acc.months[-1],
            "n_months": len(acc.months), "n_hours": acc.hours,
            "formats": ";".join(f"{a}:{b}" for a, b in sorted(acc.formats.items())),
            "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} acrr_norway static",
            "Conventions": "CF-1.8",
        })
    os.replace(tmp, path)
    stats = {f"n_{k2}": int(p[k2].sum()) for k2 in ("flag_clutter", "flag_blockage", "flag_hot")}
    stats["footprints"] = ",".join(f"{n}:{int(p['footprint'][j].sum())}"
                                   for j, n in enumerate(acc.nodes) if p["footprint"][j].any())
    stats["n_covered"] = int((p["coverage"] >= COV_FRAC).sum())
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
    log(f"{len(scans)} monthly scans")

    # ---- pass A: coverage per month, epochs ---------------------------------------
    rows, packed, ref, epoch = [], [], None, -1
    prev = None
    for path in scans:
        with _open(path) as nc:
            n_read = int(nc.n_hours_read)
            cov = coverage_mask(nc["n_valid"][:], n_read)
            row = {"month": _month_label(path), "n_read": n_read,
                   "n_expected": int(nc.n_hours_expected),
                   "formats": getattr(nc, "formats", ""),
                   "n_cov": int(cov.sum())}
        pk = np.packbits(cov)
        row["diff_prev"] = popcount(pk ^ prev) if prev is not None else 0
        if ref is None or popcount(pk ^ ref) > EPOCH_DIFF_PX:
            epoch += 1
            ref = pk
        row["epoch"] = epoch
        prev = pk
        rows.append(row)
        packed.append(pk)
    shape = cov.shape
    common = np.unpackbits(np.bitwise_and.reduce(np.array(packed), axis=0))[: cov.size]
    common = common.reshape(shape).astype(bool)
    n_common = int(common.sum())
    del packed
    log(f"pass A done: {epoch + 1} coverage epochs, common region {n_common} pixels")

    # ---- pass B: monthly stats on the common region, epoch accumulation ------------
    nodes = io.KNOWN_NODES
    epochs_out = []
    acc, cur = None, None
    for row, path in zip(rows, scans):
        if row["epoch"] != cur:
            if acc is not None:
                epochs_out.append(finish_epoch(sdir, cur, acc, scans[0]))
            acc, cur = EpochAccumulator(shape, nodes), row["epoch"]
        with _open(path) as nc:
            nv = nc["n_valid"][:]
            cov = coverage_mask(nv, row["n_read"])
            acc.add(row["month"], nc, cov)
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
    epochs_out.append(finish_epoch(sdir, cur, acc, scans[0]))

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


def finish_epoch(sdir, k, acc, grid_from):
    name = f"epoch_{k:02d}_{acc.months[0]}-{acc.months[-1]}.nc"
    log(f"epoch {k}: {acc.months[0]}..{acc.months[-1]} ({len(acc.months)} months), writing {name}")
    stats = write_epoch(os.path.join(sdir, name), k, acc, grid_from)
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

    fig, ax = plt.subplots(5, 1, figsize=(12, 13), sharex=True)
    ax[0].plot(t, col("n_cov"), color="k")
    ax[0].set_ylabel("covered pixels")
    for thr in (0.1, 0.5, 1.0, 5.0):
        ax[1].plot(t, col(f"wet_{thr:g}"), label=f">= {thr:g} mm/h")
    ax[1].set_yscale("log"); ax[1].set_ylabel("wet-hour freq.\n(common region)")
    ax[1].legend(fontsize=8, ncol=4)
    ax[2].plot(t, col("wet_intensity"), color="C3")
    ax[2].set_ylabel("mean wet intensity\n(mm/h, >= 0.1)")
    ax[3].plot(t, col("top_rate"), color="C4")
    ax[3].set_yscale("log"); ax[3].set_ylabel("saturated fraction")
    nn = [n for n in io.KNOWN_NODES if any(r.get(f"absent_{n}") for r in rows)]
    for n in nn:
        ax[4].plot(t, [r.get(f"absent_{n}", 0) or np.nan for r in rows], ".", ms=3, label=n)
    ax[4].set_ylabel("hours radar absent")
    ax[4].legend(fontsize=7, ncol=6)
    for a in ax:
        for e in epochs[1:]:
            a.axvline(dt.datetime.strptime(e["first_month"], "%Y%m"), color="0.6", lw=0.8, ls="--")
        a.grid(alpha=0.3)
    fig.suptitle("Radar ACRR-1h composite: monthly summary (dashed: coverage epochs)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log(f"wrote {path}")
