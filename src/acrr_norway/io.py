"""Reading the MET Norway radar ACRR-1h composite archive.

Conventions (verified with tools/sanity_check.py, Dec 2026):

* daily files  ROOT/YYYY/MM/<PRODUCT>.YYYYMMDD.nc, only the exact PRODUCT name is
  used (other products such as nohur0.mos... live in the same folders);
* one time step = accumulation over [t - 1h, t] (time_bnds); the file of day D holds
  the hours ending 00:00 .. 23:00 of D, so the hour ending at T is in the file of
  T's date;
* _FillValue (9.97e36) = outside radar coverage; returned as NaN.  The coverage mask
  does NOT shrink when a radar is down: missing radars give zeros, not NaN;
* two value formats:
    "old"  (2010 .. 2017-07, a few files in Aug 2017): units "mm", continuous values
           (resolution 1e-4 mm);
    "new"  (2017-07-25 onwards): units "mm/h", 8-bit log levels
           0.1 * r**k, k = 0..253, r = 1.02467  ->  0.1 .. 47.62 mm/h, 0 = no echo.
  With harmonize=True old values are mapped on the new levels (same detection floor,
  resolution and ceiling), so statistics are comparable across the whole archive;
* some files (2023-09-21..29) have an empty time:units attribute: epoch seconds are
  assumed and checked against the file date.
"""
from __future__ import annotations

import datetime as dt
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np

DEFAULT_ROOT = "/lustre/storeB/project/remotesensing/radar/acrr-norway"
PRODUCT = "norway.mos.sri-acrr-1h.noclass-clfilter-vpr-clcorr-block.utm33-1000"
VAR = "lwe_precipitation_rate"
EPOCH = dt.datetime(1970, 1, 1)
HOUR = 3600
FILL_THRESHOLD = 1e30          # anything above is _FillValue

# ---- 8-bit log levels of the "new" format --------------------------------------
LEVEL_MIN = 0.1
LEVEL_RATIO = 1.0246703624725342   # median ratio of consecutive levels, 2026-12-03
N_LEVELS = 254                     # k = 0..253
LEVELS = (LEVEL_MIN * LEVEL_RATIO ** np.arange(N_LEVELS)).astype(np.float32)
LEVEL_MAX = float(LEVELS[-1])      # ~47.62 mm/h, saturation value

KNOWN_NODES = ("noand", "nober", "nobml", "nohas", "nohfj", "nohgb",
               "nohur", "norsa", "norsg", "norst", "nosmn", "nosta")

UNIT_SECONDS = {"second": 1, "seconds": 1, "minute": 60, "minutes": 60,
                "hour": 3600, "hours": 3600, "day": 86400, "days": 86400}


# ---- time helpers ----------------------------------------------------------------
def to_sec(t: dt.datetime) -> int:
    return int((t - EPOCH).total_seconds())


def from_sec(s) -> dt.datetime:
    return EPOCH + dt.timedelta(seconds=int(s))


def iso(s) -> str:
    return from_sec(s).strftime("%Y-%m-%dT%H")


def parse_date(text: str) -> dt.datetime:
    """'%Y-%m-%dT%H' (also accepts '%Y-%m-%d' and '%Y-%m-%dT%H:%M')."""
    for fmt in ("%Y-%m-%dT%H", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"cannot parse date {text!r}, expected %Y-%m-%dT%H")


def parse_time_units(units: str) -> tuple[int, int]:
    """(seconds per unit, offset of the reference time in epoch seconds)."""
    m = re.match(
        r"\s*(\w+)\s+since\s+(\d{4})-(\d{1,2})-(\d{1,2})"
        r"(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?\s*"
        r"(?:(Z|UTC|[+-]\d{1,2}(?::?\d{2})?))?\s*$", units)
    if not m or m.group(1).lower() not in UNIT_SECONDS:
        raise ValueError(f"cannot parse time units: {units!r}")
    scale = UNIT_SECONDS[m.group(1).lower()]
    ref = dt.datetime(int(m.group(2)), int(m.group(3)), int(m.group(4)),
                      int(m.group(5) or 0), int(m.group(6) or 0), int(m.group(7) or 0))
    offset = to_sec(ref)
    tz = m.group(8)
    if tz and tz not in ("Z", "UTC"):
        sign = -1 if tz.startswith("-") else 1
        digits = tz[1:].replace(":", "")
        tzh, tzm = (int(digits[:-2]), int(digits[-2:])) if len(digits) > 2 else (int(digits), 0)
        offset -= sign * (tzh * 3600 + tzm * 60)
    return scale, offset


def hours_in_window(start: dt.datetime, end: dt.datetime) -> np.ndarray:
    """End times (epoch s) of the hourly steps inside [start, end]."""
    s, e = to_sec(start), to_sec(end)
    if e <= s:
        raise ValueError("end must be after start")
    first = s + HOUR - (s % HOUR) if s % HOUR else s + HOUR
    return np.arange(first, e + 1, HOUR, dtype=np.int64)


# ---- value format ----------------------------------------------------------------
def to_levels(a: np.ndarray) -> np.ndarray:
    """Map values on the 8-bit log levels of the new format.

    0 stays 0, values below half a level under 0.1 become 0, values above the top
    level become LEVEL_MAX, NaN stays NaN.
    """
    a = np.asarray(a, dtype=np.float32)
    out = np.where(np.isnan(a), np.float32(np.nan), np.float32(0.0))
    pos = a > 0
    if pos.any():
        k = np.rint(np.log(a[pos].astype(np.float64) / LEVEL_MIN) / np.log(LEVEL_RATIO))
        vals = np.zeros(k.shape, np.float32)
        ok = k >= 0
        vals[ok] = LEVELS[np.minimum(k[ok], N_LEVELS - 1).astype(np.int64)]
        out[pos] = vals
    return out


def offgrid_fraction(a: np.ndarray, rtol: float = 2e-3) -> float:
    """Fraction of positive values that are not on the log levels."""
    pos = a[a > 0]
    if pos.size == 0:
        return 0.0
    lev = to_levels(pos)
    return float(np.mean(np.abs(lev - pos) > rtol * pos))


def detect_format(units: str, sample: np.ndarray | None = None) -> str:
    """'old' or 'new' from the units attribute; from values if units are unknown."""
    u = (units or "").strip()
    if u == "mm":
        return "old"
    if u == "mm/h":
        return "new"
    if sample is None:
        return "unknown"
    pos = sample[sample > 0]
    if pos.size == 0:
        return "unknown"
    if np.any(pos < LEVEL_MIN * (1 - 1e-3)) or offgrid_fraction(pos) > 0.01:
        return "old"
    return "new"


# ---- files -----------------------------------------------------------------------
def file_path(root: str, day: dt.date) -> str:
    return os.path.join(root, f"{day:%Y}", f"{day:%m}", f"{PRODUCT}.{day:%Y%m%d}.nc")


@dataclass
class FileInfo:
    path: str
    day: dt.date
    ends: np.ndarray                 # epoch s, end of accumulation interval
    starts: np.ndarray               # epoch s, start of accumulation interval
    var_units: str = ""
    fmt: str = "unknown"             # old | new | unknown (decided from values)
    time_units_assumed: bool = False
    nodes: tuple = ()
    missing_nodes: tuple = ()
    warnings: list = field(default_factory=list)


def _split_nodes(text) -> tuple:
    return tuple(sorted(n.strip() for n in str(text or "").split(",") if n.strip()))


def read_file_info(nc, path: str, day: dt.date) -> FileInfo:
    tv = nc.variables["time"]
    t = np.asarray(tv[:], dtype=np.int64)
    units = getattr(tv, "units", "") or ""
    assumed = False
    if not units.strip():
        units, assumed = "seconds since 1970-01-01 00:00:00", True
    scale, off = parse_time_units(units)
    ends = t * scale + off
    if "time_bnds" in nc.variables:
        tbv = nc.variables["time_bnds"]
        tb_units = getattr(tbv, "units", "") or units
        sc2, off2 = parse_time_units(tb_units)
        tb = np.asarray(tbv[:], dtype=np.int64) * sc2 + off2
        starts, ends_b = tb[:, 0], tb[:, 1]
        if not np.array_equal(ends_b, ends):
            ends = ends_b
    else:
        starts = ends - HOUR
    info = FileInfo(path=path, day=day, ends=ends, starts=starts,
                    time_units_assumed=assumed)
    # all end times must belong to this file's date
    d0 = to_sec(dt.datetime(day.year, day.month, day.day))
    bad = (ends < d0) | (ends > d0 + 23 * HOUR)
    if bad.any():
        if assumed:
            raise ValueError(f"{path}: time units missing and times not on file date")
        info.warnings.append(f"{int(bad.sum())} steps outside file date")
    v = nc.variables[VAR]
    info.var_units = getattr(v, "units", "") or ""
    info.fmt = detect_format(info.var_units)
    if "mosaic_info" in nc.variables:
        mi = nc.variables["mosaic_info"]
        info.nodes = _split_nodes(getattr(mi, "nodes", ""))
        info.missing_nodes = _split_nodes(getattr(mi, "missing_nodes", ""))
    return info


def read_grid(path: str) -> dict:
    """Xc, Yc and projection attributes of one file."""
    import netCDF4
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        out = {"Xc": np.asarray(nc.variables["Xc"][:]),
               "Yc": np.asarray(nc.variables["Yc"][:]),
               "projection": {}}
        if "projection_utm" in nc.variables:
            p = nc.variables["projection_utm"]
            out["projection"] = {k: p.getncattr(k) for k in p.ncattrs()}
    return out


# ---- hours -----------------------------------------------------------------------
@dataclass
class Hour:
    end: int              # epoch s
    data: np.ndarray      # float32 (Yc, Xc), NaN = no coverage
    info: FileInfo
    index: int            # time index in file
    raw_offgrid: float    # fraction of positive raw values not on log levels


def iter_hours(start: dt.datetime, end: dt.datetime, root: str = DEFAULT_ROOT,
               harmonize: bool = True,
               log: Callable[[str], None] | None = print) -> Iterator[Hour]:
    """Yield the hourly fields with accumulation interval inside [start, end].

    Missing files / hours are reported through `log` and skipped; compare the yielded
    end times with hours_in_window() to find them.
    """
    import netCDF4
    log = log or (lambda msg: None)
    wanted = hours_in_window(start, end)
    days = {}
    for e in wanted:
        days.setdefault(from_sec(e).date(), []).append(int(e))
    for day, ends in sorted(days.items()):
        path = file_path(root, day)
        if not os.path.exists(path):
            log(f"MISSING FILE {path} ({len(ends)} h)")
            continue
        try:
            nc = netCDF4.Dataset(path)
        except Exception as exc:  # noqa: BLE001
            log(f"UNREADABLE {path}: {type(exc).__name__}: {exc}")
            continue
        with nc:
            nc.set_auto_mask(False)
            try:
                info = read_file_info(nc, path, day)
            except Exception as exc:  # noqa: BLE001
                log(f"BAD METADATA {path}: {type(exc).__name__}: {exc}")
                continue
            for w in info.warnings:
                log(f"WARNING {path}: {w}")
            if info.time_units_assumed:
                log(f"NOTE {os.path.basename(path)}: empty time units, epoch seconds assumed")
            v = nc.variables[VAR]
            index = {int(e): k for k, e in enumerate(info.ends)
                     if info.ends[k] - info.starts[k] == HOUR}
            n_missing = 0
            for e in ends:
                k = index.get(e)
                if k is None:
                    n_missing += 1
                    continue
                a = np.asarray(v[k, :, :], dtype=np.float32)
                a[~(a < FILL_THRESHOLD)] = np.nan     # fill and NaN -> NaN
                if info.fmt == "unknown":
                    info.fmt = detect_format("", a)
                    if info.fmt != "unknown":
                        log(f"NOTE {os.path.basename(path)}: units {info.var_units!r}, "
                            f"format detected from values: {info.fmt}")
                off = offgrid_fraction(a[a > 0]) if info.fmt != "old" else 1.0
                if harmonize and info.fmt in ("old", "unknown"):
                    a = to_levels(a)
                yield Hour(end=e, data=a, info=info, index=k, raw_offgrid=off)
            if n_missing:
                log(f"MISSING HOURS {os.path.basename(path)}: {n_missing}")
