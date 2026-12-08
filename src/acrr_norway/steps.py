"""Detection of calibration / processing steps per radar (radar-only).

For every radar, its *zone* is the set of pixels for which it is the nearest radar,
between ZONE_MIN_KM and ZONE_MAX_KM from the site (where it usually provides the data).
From the monthly scans (static QC flags excluded) three monthly statistics are
computed per zone:

    wet    = hours >= 0.1 mm/h / valid hours
    heavy  = hours >= 1 mm/h   / valid hours
    inten  = total / hours >= 0.1 mm/h          (mean wet-hour intensity)

The weather is removed by comparing each zone with its N_NEIGHBOURS nearest active
radars:  r = log(stat_zone) - median(log(stat_neighbours)); the mean seasonal cycle
of r is removed (calendar-month climatology) to give an anomaly series.  Binary
segmentation finds mean shifts; a step is kept when it is >= MIN_STEP (in log, 0.26 =
30 %), both segments last >= MIN_SEG months, and the shift is >= T_MIN robust standard
errors (conservative: monthly anomalies are autocorrelated).

Output: OUT/static/steps.csv (radar, month of the new level, statistic, ratio, t) and
steps.png.  norm.py uses the steps (union over statistics, merged within 2 months)
as additional *local* boundaries in the blocks of that radar's zone.
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import os

import numpy as np

from . import io, radars

ZONE_MIN_KM = 20.0
ZONE_MAX_KM = 150.0
N_NEIGHBOURS = 3
MIN_VALID_FRAC = 0.3      # zone month used if >= 30 % of its pixel-hours are valid
MIN_STEP = 0.26           # log ratio (30 %)
MIN_SEG = 6               # months
T_MIN = 6.0
MERGE_MONTHS = 2
STATS = ("wet", "heavy", "inten")
I01, I1 = 0, 3            # indices of 0.1 and 1.0 in scan.THRESHOLDS


def log(msg: str) -> None:
    print(f"{dt.datetime.now(dt.timezone.utc):%H:%M:%S} {msg}", flush=True)


def zones(xc, yc, sites) -> np.ndarray:
    """Zone index per pixel (index into list(sites)), -1 outside all zones."""
    idx, dist, _, _ = radars.nearest_radar(xc, yc, sites)
    z = np.where((idx >= 0) & (dist >= ZONE_MIN_KM) & (dist <= ZONE_MAX_KM), idx, -1)
    return z.astype(np.int16)


def binary_segmentation(x: np.ndarray, sigma: float, lo: int = 0, hi: int | None = None,
                        found: list | None = None) -> list:
    """Circular binary segmentation: in x[lo:hi] find either one split (new level from
    i on) or an episode [i, j) that differs from the rest; recurse on the parts.
    Returns [(index where a new level starts, log step, t)]."""
    found = [] if found is None else found
    hi = len(x) if hi is None else hi
    seg = x[lo:hi]
    n = len(seg)
    if n < 2 * MIN_SEG or sigma <= 0:
        return found
    cs = np.concatenate([[0.0], np.cumsum(seg)])
    tot = cs[-1]
    best = (0.0, None, None, 0.0)                     # t, i, j, step (inside - outside)
    for i in range(0, n - MIN_SEG + 1):
        for j in range(i + MIN_SEG, n + 1):
            k_in = j - i
            k_out = n - k_in
            if k_out < MIN_SEG:
                continue
            m_in = (cs[j] - cs[i]) / k_in
            m_out = (tot - (cs[j] - cs[i])) / k_out
            t = abs(m_in - m_out) / (sigma * np.sqrt(1.0 / k_in + 1.0 / k_out))
            if t > best[0]:
                best = (t, i, j, m_in - m_out)
    t, i, j, d = best
    if i is None or t < T_MIN or abs(d) < MIN_STEP:
        return found
    cuts = [c for c in (i, j) if 0 < c < n]
    for c in cuts:
        found.append((lo + c, d if c == i else -d, t))
    edges = [0] + cuts + [n]
    for e0, e1 in zip(edges[:-1], edges[1:]):
        binary_segmentation(x, sigma, lo + e0, lo + e1, found)
    return found


def detect(series: np.ndarray) -> list:
    """Steps in a monthly anomaly series with NaN gaps: [(index, log_step, t)]."""
    ok = np.isfinite(series)
    if ok.sum() < 2 * MIN_SEG:
        return []
    x = series[ok]
    d = np.diff(x)
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    pos = np.nonzero(ok)[0]
    return sorted((int(pos[i]), float(s), float(t)) for i, s, t in binary_segmentation(x, sigma))


def monthly_zone_stats(out: str):
    """months, codes, sums[month, zone, (valid, wet01, wet1, total)]."""
    import netCDF4
    from .static import list_scans, _month_label, QC_CLUTTER, QC_HOT, QC_NOISY, QC_STRONG
    scans = list_scans(out)
    if not scans:
        raise SystemExit(f"no scans in {out}/scan")
    with netCDF4.Dataset(scans[0]) as nc:
        xc, yc = nc["Xc"][:], nc["Yc"][:]
        proj = nc["projection_utm"].getncattr("proj4") if "proj4" in nc["projection_utm"].ncattrs() else radars.UTM33
    sites = radars.site_xy(proj)
    codes = list(sites)
    z = zones(xc, yc, sites)
    zflat = z.ravel()
    inz = zflat >= 0
    nz = len(codes)
    months = [_month_label(p) for p in scans]
    sums = np.zeros((len(scans), nz, 4), np.float64)
    # static QC masks per epoch
    epochs = []
    ep = os.path.join(out, "static", "epochs.csv")
    if os.path.exists(ep):
        with open(ep, newline="") as fh:
            epochs = list(csv.DictReader(fh))
    masks = {}
    bad_bits = QC_CLUTTER | QC_HOT | QC_NOISY | QC_STRONG
    for t, (path, mon) in enumerate(zip(scans, months)):
        e = next((r for r in epochs if r["first_month"] <= mon <= r["last_month"]), None)
        keep = inz.copy()
        if e is not None:
            if e["file"] not in masks:
                with netCDF4.Dataset(os.path.join(out, "static", e["file"])) as nc:
                    nc.set_auto_mask(False)
                    masks = {e["file"]: (nc["qc_static"][:].ravel() & bad_bits) == 0}
            keep &= masks[e["file"]]
        with netCDF4.Dataset(path) as nc:
            nc.set_auto_mask(False)
            nv = nc["n_valid"][:].ravel().astype(np.float64)
            w01 = nc["n_ge"][I01, :, :].ravel().astype(np.float64)
            w1 = nc["n_ge"][I1, :, :].ravel().astype(np.float64)
            tot = nc["total"][:].ravel().astype(np.float64)
        tot = np.where(np.isfinite(tot), tot, 0.0)
        zz = zflat[keep]
        for j, arr in enumerate((nv, w01, w1, tot)):
            sums[t, :, j] = np.bincount(zz, weights=arr[keep], minlength=nz)
        if t % 24 == 0:
            log(f"read {mon}")
    npix = np.bincount(zflat[inz], minlength=nz).astype(np.float64)
    return months, codes, sites, sums, npix


def anomalies(months, codes, sites, sums, npix):
    """Anomaly series per zone and statistic: dict[(code, stat)] -> array(len(months))."""
    nv, w01, w1, tot = (sums[:, :, j] for j in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        hours = np.array([int(m[4:6]) for m in months])  # calendar month
        stats = {"wet": w01 / nv, "heavy": w1 / nv, "inten": tot / w01}
        # zone active in a month: enough valid pixel-hours (~ 720 h x pixels)
        active = nv >= MIN_VALID_FRAC * 720 * npix[None, :]
    xy = np.array([sites[c] for c in codes])
    d = np.hypot(xy[:, 0][:, None] - xy[:, 0][None, :], xy[:, 1][:, None] - xy[:, 1][None, :])
    out = {}
    for k, c in enumerate(codes):
        order = [j for j in np.argsort(d[k]) if j != k]
        for s in STATS:
            v = stats[s]
            r = np.full(len(months), np.nan)
            for t in range(len(months)):
                if not active[t, k] or not np.isfinite(v[t, k]) or v[t, k] <= 0:
                    continue
                nb = [j for j in order if active[t, j] and np.isfinite(v[t, j]) and v[t, j] > 0][:N_NEIGHBOURS]
                if len(nb) < 2:
                    continue
                r[t] = np.log(v[t, k]) - np.median(np.log(v[t, nb]))
            # remove calendar-month climatology
            a = r.copy()
            for m in range(1, 13):
                sel = (hours == m) & np.isfinite(r)
                if sel.sum() >= 2:
                    a[hours == m] = r[hours == m] - np.median(r[sel])
            out[(c, s)] = a
    return out


def run(out: str) -> int:
    months, codes, sites, sums, npix = monthly_zone_stats(out)
    an = anomalies(months, codes, sites, sums, npix)
    rows = []
    for (c, s), a in an.items():
        for i, step, t in detect(a):
            rows.append({"radar": c, "month": months[i], "stat": s,
                         "ratio": f"{np.exp(step):.2f}", "t": f"{t:.1f}"})
    rows.sort(key=lambda r: (r["radar"], r["month"], r["stat"]))
    sdir = os.path.join(out, "static")
    os.makedirs(sdir, exist_ok=True)
    p = os.path.join(sdir, "steps.csv")
    with open(p + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["radar", "month", "stat", "ratio", "t"])
        w.writeheader()
        w.writerows(rows)
    os.replace(p + ".tmp", p)
    log(f"{len(rows)} steps -> {p}")
    for r in rows:
        log(f"  {r['radar']:6s} {r['month']} {r['stat']:6s} x{r['ratio']}  t={r['t']}")
    plot(os.path.join(sdir, "steps.png"), months, codes, an, rows)
    return 0


def plot(path, months, codes, an, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    t = [dt.datetime.strptime(m, "%Y%m") for m in months]
    fig, ax = plt.subplots(len(codes), 1, figsize=(13, 2.0 * len(codes)), sharex=True)
    for k, c in enumerate(codes):
        for s, col in zip(STATS, ("C0", "C1", "C3")):
            ax[k].plot(t, an[(c, s)], color=col, lw=0.9, label=s)
        for r in rows:
            if r["radar"] == c:
                ax[k].axvline(dt.datetime.strptime(r["month"], "%Y%m"), color="k", lw=1.2)
        ax[k].axhline(0, color="0.5", lw=0.6)
        ax[k].set_ylabel(f"{c}\n{radars.RADARS[c][0]}", fontsize=8)
        ax[k].set_ylim(-1.5, 1.5)
        ax[k].grid(alpha=0.3)
    ax[0].legend(fontsize=7, ncol=3, loc="upper left")
    fig.suptitle("log(zone / neighbouring radars), seasonal cycle removed; black: detected steps")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    log(f"wrote {path}")


def load_steps(out: str) -> dict:
    """radar -> sorted list of months (YYYYMM) where a new level starts (merged)."""
    p = os.path.join(out, "static", "steps.csv")
    if not os.path.exists(p):
        return {}
    by = {}
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            by.setdefault(r["radar"], set()).add(r["month"])
    merged = {}
    for c, ms in by.items():
        keep = []
        for m in sorted(ms):
            mi = int(m[:4]) * 12 + int(m[4:]) - 1
            if keep and mi - (int(keep[-1][:4]) * 12 + int(keep[-1][4:]) - 1) <= MERGE_MONTHS:
                continue
            keep.append(m)
        merged[c] = keep
    return merged
