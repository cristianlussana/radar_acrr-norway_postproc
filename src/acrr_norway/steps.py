"""Detection of calibration / processing steps per radar (radar-only).

For every radar and network epoch in which it is active (static epoch files,
attribute active_radars), its *zone* is the set of pixels for which it is the nearest
*active* radar, between ZONE_MIN_KM and ZONE_MAX_KM from the site.
From the monthly scans (static QC flags excluded) three monthly statistics are
computed per zone:

    wet    = hours >= 0.1 mm/h / valid hours
    heavy  = hours >= 1 mm/h   / valid hours
    inten  = total / hours >= 0.1 mm/h          (mean wet-hour intensity)

The weather is removed by comparing each zone with its N_NEIGHBOURS nearest active
radars:  r = log(stat_zone) - median(log(stat_neighbours)).  Per network epoch the
calendar-month climatology of r is removed (anomaly a), and a is divided by the
calendar-month noise level (robust spread over all years; the "heavy" statistic is
much noisier in dry winter months).  Circular binary segmentation runs separately
inside each network epoch (network changes are handled by the epochs themselves) and
gives candidate steps (>= MIN_STEP in log, 0.26 = 30 %; >= MIN_SEG months on each
side; >= T_MIN robust standard errors).  A candidate is kept when it is confirmed by
at least two statistics within MERGE_MONTHS, or when one statistic alone shows it
with t >= T_STRONG and a ratio of at least exp(STRONG_STEP).

Output: OUT/static/steps.csv (radar, month of the new level, statistic, ratio, t, kept)
and steps.png.  norm.py uses the steps (union over statistics, merged within 2 months)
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
T_STRONG = 10.0
STRONG_STEP = 0.405        # log(1.5)
NOISE_FLOOR = 0.05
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
    """months, codes, sites, sums[month, zone, (valid, wet01, wet1, total)],
    npix[month, zone], epoch index per month."""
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
    nz = len(codes)
    months = [_month_label(p) for p in scans]
    epochs = []
    ep = os.path.join(out, "static", "epochs.csv")
    if os.path.exists(ep):
        with open(ep, newline="") as fh:
            epochs = list(csv.DictReader(fh))
    bad_bits = QC_CLUTTER | QC_HOT | QC_NOISY | QC_STRONG
    per_epoch = {}

    def epoch_maps(e):
        key = e["file"] if e else None
        if key not in per_epoch:
            active = codes
            keep = None
            if e is not None:
                with netCDF4.Dataset(os.path.join(out, "static", e["file"])) as nc:
                    nc.set_auto_mask(False)
                    keep = (nc["qc_static"][:].ravel() & bad_bits) == 0
                    act = str(getattr(nc, "active_radars", "")).split()
                    active = [c for c in codes if c in act] or codes
            z_act = zones(xc, yc, {c: sites[c] for c in active}).ravel()
            z = np.where(z_act >= 0, np.array([codes.index(c) for c in active] + [-1])[z_act], -1)
            ok = z >= 0
            if keep is not None:
                ok &= keep
            per_epoch.clear()
            per_epoch[key] = (z, ok, np.bincount(z[ok], minlength=nz).astype(np.float64))
        return per_epoch[key]

    sums = np.zeros((len(scans), nz, 4), np.float64)
    npix = np.zeros((len(scans), nz), np.float64)
    eidx = np.zeros(len(scans), np.int32)
    for t, (path, mon) in enumerate(zip(scans, months)):
        e = next((r for r in epochs if r["first_month"] <= mon <= r["last_month"]), None)
        eidx[t] = epochs.index(e) if e is not None else 0
        z, ok, npx = epoch_maps(e)
        with netCDF4.Dataset(path) as nc:
            nc.set_auto_mask(False)
            nv = nc["n_valid"][:].ravel().astype(np.float64)
            w01 = nc["n_ge"][I01, :, :].ravel().astype(np.float64)
            w1 = nc["n_ge"][I1, :, :].ravel().astype(np.float64)
            tot = nc["total"][:].ravel().astype(np.float64)
        tot = np.where(np.isfinite(tot), tot, 0.0)
        zz = z[ok]
        for j, arr in enumerate((nv, w01, w1, tot)):
            sums[t, :, j] = np.bincount(zz, weights=arr[ok], minlength=nz)
        npix[t] = npx
        if t % 24 == 0:
            log(f"read {mon}")
    return months, codes, sites, sums, npix, eidx


def anomalies(months, codes, sites, sums, npix, eidx):
    """dict[(code, stat)] -> (a, zs): log anomaly and anomaly / calendar-month noise."""
    nv, w01, w1, tot = (sums[:, :, j] for j in range(4))
    cal = np.array([int(m[4:6]) for m in months])
    with np.errstate(invalid="ignore", divide="ignore"):
        stats = {"wet": w01 / nv, "heavy": w1 / nv, "inten": tot / w01}
        active = (npix > 0) & (nv >= MIN_VALID_FRAC * 720 * npix)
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
            a = np.full(len(months), np.nan)
            for e in np.unique(eidx):                  # climatology per network epoch
                seg = eidx == e
                rs = r[seg]
                if np.isfinite(rs).sum() == 0:
                    continue
                base = np.nanmedian(rs)
                cl = np.full(13, base)
                for m in range(1, 13):
                    sel = seg & (cal == m) & np.isfinite(r)
                    if sel.sum() >= 2:
                        cl[m] = np.median(r[sel])
                a[seg] = r[seg] - cl[cal[seg]]
            scale = np.full(13, np.nan)
            for m in range(1, 13):
                sel = (cal == m) & np.isfinite(a)
                if sel.sum() >= 4:
                    scale[m] = max(1.4826 * np.median(np.abs(a[sel] - np.median(a[sel]))), NOISE_FLOOR)
            sc = scale[cal]
            sc = np.where(np.isfinite(sc), sc, np.nanmedian(scale) if np.isfinite(scale).any() else 1.0)
            out[(c, s)] = (a, a / sc)
    return out


def candidates(a: np.ndarray, zs: np.ndarray, eidx: np.ndarray) -> list:
    """Steps detected inside each network epoch: [(index, log step, t)].  The log step
    is the difference of the medians of `a` after and before the cut."""
    res = []
    for e in np.unique(eidx):
        idx = np.nonzero(eidx == e)[0]
        found = detect(zs[idx])
        if not found:
            continue
        cuts = sorted(f[0] for f in found)
        bounds = [0] + cuts + [len(idx)]
        tmap = {f[0]: f[2] for f in found}
        seg_a = a[idx]
        for i, c in enumerate(cuts):
            before = seg_a[bounds[i]:c]
            after = seg_a[c:bounds[i + 2]]
            if np.isfinite(before).sum() and np.isfinite(after).sum():
                step = np.nanmedian(after) - np.nanmedian(before)
                if abs(step) >= MIN_STEP:
                    res.append((int(idx[c]), float(step), float(tmap[c])))
    return res


def confirm(cands: list) -> list:
    """cands: [(month index, stat, log step, t)] of one radar -> same list + kept flag."""
    out = []
    for i, (mi, st, step, t) in enumerate(cands):
        others = {s2 for (m2, s2, _, _) in cands if s2 != st and abs(m2 - mi) <= MERGE_MONTHS}
        strong = t >= T_STRONG and abs(step) >= STRONG_STEP
        out.append((mi, st, step, t, bool(others) or strong))
    return out


def run(out: str) -> int:
    months, codes, sites, sums, npix, eidx = monthly_zone_stats(out)
    an = anomalies(months, codes, sites, sums, npix, eidx)
    rows = []
    for c in codes:
        cands = []
        for s in STATS:
            a, zs = an[(c, s)]
            cands += [(i, s, step, t) for i, step, t in candidates(a, zs, eidx)]
        for mi, st, step, t, kept in confirm(cands):
            rows.append({"radar": c, "month": months[mi], "stat": st, "ratio": f"{np.exp(step):.2f}",
                         "t": f"{t:.1f}", "kept": int(kept)})
    rows.sort(key=lambda r: (r["radar"], r["month"], r["stat"]))
    sdir = os.path.join(out, "static")
    os.makedirs(sdir, exist_ok=True)
    p = os.path.join(sdir, "steps.csv")
    with open(p + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["radar", "month", "stat", "ratio", "t", "kept"])
        w.writeheader()
        w.writerows(rows)
    os.replace(p + ".tmp", p)
    nk = sum(r["kept"] for r in rows)
    log(f"{len(rows)} candidate steps, {nk} kept -> {p}")
    for r in rows:
        log(f"  {'KEPT' if r['kept'] else '    '} {r['radar']:6s} {r['month']} {r['stat']:6s} "
            f"x{r['ratio']}  t={r['t']}")
    plot(os.path.join(sdir, "steps.png"), months, codes, {k: v[0] for k, v in an.items()}, rows)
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
                kept = int(r.get("kept", 1))
                ax[k].axvline(dt.datetime.strptime(r["month"], "%Y%m"), color="k" if kept else "0.6",
                              lw=1.4 if kept else 0.8, ls="-" if kept else "--")
        ax[k].axhline(0, color="0.5", lw=0.6)
        ax[k].set_ylabel(f"{c}\n{radars.RADARS[c][0]}", fontsize=8)
        ax[k].set_ylim(-1.5, 1.5)
        ax[k].grid(alpha=0.3)
    ax[0].legend(fontsize=7, ncol=3, loc="upper left", framealpha=0.9)
    fig.suptitle("log(zone / neighbouring active radars), seasonal cycle removed per epoch; "
                 "black: kept steps, grey dashed: rejected candidates")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=110)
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
            if str(r.get("kept", "1")) in ("1", "True"):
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
