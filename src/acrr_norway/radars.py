"""MET Norway weather radar sites and composite geometry.

Coordinates (WGS84) and antenna / site heights from the WMO Weather Radar Database /
MET Norway records (provided Dec 2026).  Whether a radar is active in a network epoch
is decided from the data (static.py), not from this table.
"""
from __future__ import annotations

import numpy as np

# code: (name, latitude, longitude, antenna height m a.s.l.)
RADARS = {
    "nohgb": ("Hægebostad", 58.3601, 7.1600, 631),
    "nohur": ("Hurum", 59.6272, 10.5636, 363),
    "nobml": ("Bømlo", 59.8530, 5.0907, 104),
    "nohfj": ("Hafjell", 61.2318033, 10.5272670, 1064),
    "nosta": ("Stad", 62.1870627, 5.1274234, 495),
    "norsa": ("Rissa", 63.6904925, 10.2038002, 604),
    "nosmn": ("Sømna", 65.2198277, 11.9925171, 302),
    "norst": ("Røst", 67.5304526, 12.0988871, 3),
    "noand": ("Andøya", 69.2413625, 16.0028000, 433),
    "nohas": ("Hasvik", 70.6051317, 22.4429364, 437),
    "nober": ("Berlevåg", 70.7953, 28.9189, 474),
    "norsg": ("Rássegálvárri", 69.2186, 23.4397, 604),   # Kautokeino, from ~2025-08
}
CODES = tuple(RADARS)
MAX_RANGE_KM = 240.0
UTM33 = "+proj=utm +zone=33 +ellps=WGS84 +datum=WGS84 +units=m +no_defs"


def site_xy(proj4: str = UTM33, radars: dict | None = None) -> dict:
    """code -> (x, y) in metres in the composite projection."""
    from pyproj import Transformer
    radars = radars or RADARS
    tr = Transformer.from_crs("EPSG:4326", proj4, always_xy=True)
    return {c: tr.transform(v[2], v[1]) for c, v in radars.items()}


def nearest_radar(xc: np.ndarray, yc: np.ndarray, sites: dict,
                  max_range_km: float = MAX_RANGE_KM):
    """For every pixel: index of the nearest radar in `sites` (-1 if none within
    range), distance (km) and azimuth (deg, clockwise from grid north) to it, and the
    number of radars within range."""
    codes = list(sites)
    x = (np.asarray(xc, np.float64) / 1000.0)[None, :]
    y = (np.asarray(yc, np.float64) / 1000.0)[:, None]
    shape = (y.shape[0], x.shape[1])
    best = np.full(shape, np.inf, np.float32)
    idx = np.full(shape, -1, np.int8)
    n_in = np.zeros(shape, np.uint8)
    for k, c in enumerate(codes):
        sx, sy = sites[c][0] / 1000.0, sites[c][1] / 1000.0
        d = np.hypot(x - sx, y - sy).astype(np.float32)
        n_in += d <= max_range_km
        closer = d < best
        best[closer] = d[closer]
        idx[closer] = k
    idx[best > max_range_km] = -1
    az = np.full(shape, np.nan, np.float32)
    for k, c in enumerate(codes):
        m = idx == k
        if m.any():
            sx, sy = sites[c][0] / 1000.0, sites[c][1] / 1000.0
            xx = np.broadcast_to(x, shape)[m] - sx
            yy = np.broadcast_to(y, shape)[m] - sy
            az[m] = np.degrees(np.arctan2(xx, yy)) % 360.0
    dist = np.where(idx >= 0, best, np.nan).astype(np.float32)
    return idx, dist, az, n_in


def azimuthal_reference(f: np.ndarray, valid: np.ndarray, idx: np.ndarray,
                        dist: np.ndarray, az: np.ndarray, n_radars: int,
                        dr: float = 2.0, daz: float = 2.0, half_az: float = 22.0,
                        half_r: int = 1, min_range: float = 6.0) -> np.ndarray:
    """Reference value for each pixel: median, over neighbouring azimuths
    (+-half_az deg) and ranges (+-half_r bins), of the polar-binned field of the
    nearest radar.  Radial artefacts (spokes, blocked sectors) narrower than about
    half the azimuth window stand out as f / reference far from 1."""
    from numpy.lib.stride_tricks import sliding_window_view
    ref = np.full(f.shape, np.nan, np.float32)
    naz = int(round(360.0 / daz))
    w = int(round(half_az / daz))
    for k in range(n_radars):
        sel = valid & (idx == k) & np.isfinite(f) & (dist >= min_range)
        if sel.sum() < 100:
            continue
        rb = (dist[sel] / dr).astype(np.int64)
        ab = (az[sel] / daz).astype(np.int64) % naz
        nr = int(rb.max()) + 1
        flat = rb * naz + ab
        s = np.bincount(flat, weights=f[sel].astype(np.float64), minlength=nr * naz)
        c = np.bincount(flat, minlength=nr * naz)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(c > 0, s / c, np.nan).reshape(nr, naz)
        mp = np.concatenate([m[:, -w:], m, m[:, :w]], axis=1)
        mp = np.pad(mp, ((half_r, half_r), (0, 0)), mode="edge")
        win = sliding_window_view(mp, (2 * half_r + 1, 2 * w + 1))
        win = win.reshape(nr, naz, -1)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(win, axis=-1)
        ref[sel] = med[rb, ab]
    return ref
