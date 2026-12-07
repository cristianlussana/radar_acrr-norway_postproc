"""Quality control of hourly fields (radar-only).

Frame level (whole hour)
  * saturation: >= FRAME_TOP_MIN pixels at the 47.62 mm/h ceiling AND these are
    >= FRAME_TOP_FRAC of the wet pixels.  Real storms saturate << 1 % of the wet
    pixels; the corrupted frames of 2013 saturate 20-50 % (100-180 k pixels).
  * jumps: domain mean or wet fraction much larger than the median of the
    neighbouring hours (+-FRAME_NEIGHBOURS h).

Pixel level
  * isolated saturation: pixel at the ceiling with fewer than SAT_MIN_NEIGHBOURS
    neighbours >= SAT_NEIGHBOUR_VALUE in a 3x3 box -> missing;
  * speckle: echo with fewer than SPECKLE_MIN_NEIGHBOURS wet pixels in a 5x5 km box
    over the previous, same and next hour (itself excluded) -> 0 (false echo).
"""
from __future__ import annotations

import numpy as np

from . import io

WET = io.LEVEL_MIN * (1 - 1e-4)
TOP = io.LEVEL_MAX * (1 - 1e-4)

FRAME_TOP_MIN = 200
FRAME_TOP_FRAC = 0.02
FRAME_NEIGHBOURS = 3
FRAME_JUMP_FACTOR = 4.0
FRAME_JUMP_MIN_MEAN = 0.3       # mm/h, domain mean
FRAME_JUMP_MIN_WETFRAC = 0.5

SAT_NEIGHBOUR_VALUE = 5.0
SAT_MIN_NEIGHBOURS = 3
SPECKLE_BOX = 5
SPECKLE_MIN_NEIGHBOURS = 3


def frame_stats(a: np.ndarray) -> dict:
    cov = ~np.isnan(a)
    with np.errstate(invalid="ignore"):
        n_wet = int(np.sum(a >= WET))
        n_top = int(np.sum(a >= TOP))
    n_cov = int(cov.sum())
    return {"n_cov": n_cov, "n_wet": n_wet, "n_top": n_top,
            "wet_frac": n_wet / n_cov if n_cov else np.nan,
            "mean": float(np.nanmean(a)) if n_cov else np.nan}


def frame_saturation_bad(stats: dict) -> bool:
    return (stats["n_top"] >= FRAME_TOP_MIN
            and stats["n_top"] >= FRAME_TOP_FRAC * max(stats["n_wet"], 1))


def frame_jump_bad(stats_list: list[dict]) -> list[bool]:
    """Jump test of each hour against the median of its +-FRAME_NEIGHBOURS
    neighbours (list in time order, consecutive hours)."""
    means = np.array([s["mean"] for s in stats_list], float)
    wf = np.array([s["wet_frac"] for s in stats_list], float)
    out = []
    n = len(stats_list)
    for i in range(n):
        lo, hi = max(0, i - FRAME_NEIGHBOURS), min(n, i + FRAME_NEIGHBOURS + 1)
        nb = [j for j in range(lo, hi) if j != i]
        if len(nb) < 2:
            out.append(False)
            continue
        m_ref = np.nanmedian(means[nb])
        w_ref = np.nanmedian(wf[nb])
        bad = ((means[i] > FRAME_JUMP_MIN_MEAN and means[i] > FRAME_JUMP_FACTOR * max(m_ref, 1e-3))
               or (wf[i] > FRAME_JUMP_MIN_WETFRAC and wf[i] > FRAME_JUMP_FACTOR * max(w_ref, 1e-3)))
        out.append(bool(bad))
    return out


def isolated_saturation(a: np.ndarray) -> np.ndarray:
    """Mask of saturated pixels without enough strong neighbours."""
    from scipy import ndimage
    with np.errstate(invalid="ignore"):
        top = a >= TOP
        if not top.any():
            return top
        strong = (a >= SAT_NEIGHBOUR_VALUE).astype(np.float32)
    n = ndimage.uniform_filter(strong, 3, mode="constant") * 9 - strong
    return top & (n < SAT_MIN_NEIGHBOURS - 0.5)


def wet_mask(a: np.ndarray | None) -> np.ndarray | None:
    if a is None:
        return None
    with np.errstate(invalid="ignore"):
        return a >= WET


def speckle(wet_prev, wet, wet_next) -> np.ndarray:
    """Echoes with fewer than SPECKLE_MIN_NEIGHBOURS wet pixels in a
    SPECKLE_BOX km box over the previous, same and next hour (itself excluded)."""
    from scipy import ndimage
    s = wet.astype(np.float32)
    for w in (wet_prev, wet_next):
        if w is not None:
            s = s + w.astype(np.float32)
    box = SPECKLE_BOX * SPECKLE_BOX
    n = ndimage.uniform_filter(s, SPECKLE_BOX, mode="constant") * box - wet
    return wet & (n < SPECKLE_MIN_NEIGHBOURS - 0.5)


# ---------------------------------------------------------------------------------
# anomalous propagation / sea and ground clutter indices (diagnostic)
# ---------------------------------------------------------------------------------
# Rain is smooth at 1 km and its fine structure moves within an hour; clutter
# (anaprop over sea or land) is speckled/streaky and stands still.
#   texture       T: local std (5x5 km) of log10(max(value, 0.05)), averaged over the wet
#                    pixels of a 15x15 km box
#   stationarity  S: correlation, in a 15x15 km box, of the small-scale anomaly
#                    (log value minus its 5x5 km mean) of this hour with the previous hour
# A pixel-hour is "anaprop-like" when S >= ANAPROP_S and T >= ANAPROP_T, or, when S is
# not available (no previous hour), when T >= ANAPROP_T_ALONE.
# Thresholds checked by eye with tools/animate_hours.py (Dec 2026) on 2014-07-23,
# 2017-02-14, 2018-06-30, 2018-10-17 (clutter) and 2023-08-07 (widespread rain: S alone
# exceeds 0.5 in patches, T stays ~0 -> both conditions are needed).
CLUTTER_LOG_FLOOR = 0.05
CLUTTER_INNER = 5
CLUTTER_OUTER = 15
CLUTTER_MIN_WETFRAC = 0.05
ANAPROP_S = 0.5
ANAPROP_T = 0.25
ANAPROP_T_ALONE = 0.45


def _log_field(a):
    x = np.where(np.isnan(a), CLUTTER_LOG_FLOOR, np.maximum(a, CLUTTER_LOG_FLOOR))
    return np.log10(x).astype(np.float32)


def clutter_indices(a: np.ndarray, a_prev: np.ndarray | None):
    """Texture T and stationarity S (float32, NaN where not computable)."""
    from scipy import ndimage
    uf = ndimage.uniform_filter
    cov = ~np.isnan(a)
    L = _log_field(a)
    m5 = uf(L, CLUTTER_INNER, mode="nearest")
    v5 = np.maximum(uf(L * L, CLUTTER_INNER, mode="nearest") - m5 * m5, 0)
    tex = np.sqrt(v5)
    with np.errstate(invalid="ignore"):
        wet = (a >= WET).astype(np.float32)
    fw = uf(wet, CLUTTER_OUTER, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        T = uf(tex * wet, CLUTTER_OUTER, mode="constant") / fw
    ok = cov & (fw >= CLUTTER_MIN_WETFRAC)
    T = np.where(ok, T, np.nan).astype(np.float32)
    if a_prev is None:
        return T, np.full(a.shape, np.nan, np.float32)
    Lp = _log_field(a_prev)
    H = L - m5
    Hp = Lp - uf(Lp, CLUTTER_INNER, mode="nearest")
    mh, mp = uf(H, CLUTTER_OUTER), uf(Hp, CLUTTER_OUTER)
    cov_hp = uf(H * Hp, CLUTTER_OUTER) - mh * mp
    var_h = np.maximum(uf(H * H, CLUTTER_OUTER) - mh * mh, 1e-6)
    var_p = np.maximum(uf(Hp * Hp, CLUTTER_OUTER) - mp * mp, 1e-6)
    S = cov_hp / np.sqrt(var_h * var_p)
    with np.errstate(invalid="ignore"):
        wet_p = (a_prev >= WET).astype(np.float32)
    okp = ok & (uf(wet_p, CLUTTER_OUTER, mode="constant") >= CLUTTER_MIN_WETFRAC) & ~np.isnan(a_prev)
    S = np.where(okp, S, np.nan).astype(np.float32)
    return T, S


def anaprop_like(T, S):
    with np.errstate(invalid="ignore"):
        return ((S >= ANAPROP_S) & (T >= ANAPROP_T)) | (np.isnan(S) & (T >= ANAPROP_T_ALONE))
