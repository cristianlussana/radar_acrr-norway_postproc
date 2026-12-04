import datetime as dt

import numpy as np
import pytest

from acrr_norway import io
from synth import make_day, NX, NY


def test_levels_identity_and_ceiling():
    assert io.LEVEL_MAX == pytest.approx(47.62, abs=0.01)
    np.testing.assert_array_equal(io.to_levels(io.LEVELS), io.LEVELS)
    a = np.array([0, 0.05, 0.0989, 0.1, 0.101, 60.0, np.nan], np.float32)
    out = io.to_levels(a)
    assert out[0] == 0 and out[1] == 0 and out[2] == pytest.approx(0.1)
    assert out[3] == pytest.approx(0.1) and out[4] == pytest.approx(0.1)
    assert out[5] == pytest.approx(io.LEVEL_MAX) and np.isnan(out[6])
    assert io.offgrid_fraction(io.LEVELS) == 0


def test_detect_format():
    assert io.detect_format("mm") == "old"
    assert io.detect_format("mm/h") == "new"
    assert io.detect_format("", np.array([0, 0.0123, 0.5], np.float32)) == "old"
    assert io.detect_format("", io.LEVELS[:50]) == "new"


def test_hours_in_window():
    e = io.hours_in_window(dt.datetime(2026, 12, 3, 6), dt.datetime(2026, 12, 4, 6))
    assert len(e) == 24
    assert io.iso(e[0]) == "2026-12-03T07" and io.iso(e[-1]) == "2026-12-04T06"


def test_window_across_files(tmp_path):
    root = str(tmp_path)
    make_day(root, dt.date(2026, 12, 3))
    make_day(root, dt.date(2026, 12, 4), skip_steps=(3,))
    # another product in the same folder must be ignored
    make_day(root, dt.date(2026, 12, 4), product="nohur0.mos.sri-acrr-1h.x", value=99.0)
    msgs = []
    hours = list(io.iter_hours(dt.datetime(2026, 12, 3, 6), dt.datetime(2026, 12, 4, 6),
                               root=root, log=msgs.append))
    ends = [io.iso(h.end) for h in hours]
    assert len(hours) == 23 and "2026-12-04T03" not in ends
    assert ends[0] == "2026-12-03T07" and ends[-1] == "2026-12-04T06"
    assert hours[0].info.day == dt.date(2026, 12, 3) and hours[0].index == 7
    assert hours[-1].info.day == dt.date(2026, 12, 4)
    assert any("MISSING HOURS" in m for m in msgs)
    a = hours[0].data
    assert a.shape == (NY, NX) and np.isnan(a[:4, :5]).all() and not np.isnan(a[5:]).any()
    assert np.nanmax(a) <= io.LEVEL_MAX


def test_old_format_harmonized(tmp_path):
    root = str(tmp_path)
    make_day(root, dt.date(2014, 1, 15), fmt="old")
    hours = list(io.iter_hours(dt.datetime(2014, 1, 15, 0), dt.datetime(2014, 1, 15, 3),
                               root=root, log=None))
    assert len(hours) == 3 and hours[0].info.fmt == "old"
    for h in hours:
        pos = h.data[h.data > 0]
        assert pos.min() >= 0.0999 and io.offgrid_fraction(pos) == 0
    raw = list(io.iter_hours(dt.datetime(2014, 1, 15, 0), dt.datetime(2014, 1, 15, 3),
                             root=root, harmonize=False, log=None))
    assert np.nanmin(raw[0].data[raw[0].data > 0]) < 0.1


def test_empty_time_units(tmp_path):
    root = str(tmp_path)
    make_day(root, dt.date(2023, 9, 22), time_units="")
    msgs = []
    hours = list(io.iter_hours(dt.datetime(2023, 9, 22, 0), dt.datetime(2023, 9, 23, 0),
                               root=root, log=msgs.append))
    assert len(hours) == 23  # hour ending 2023-09-23T00 is in the (missing) next file
    assert hours[0].info.time_units_assumed
    assert any("MISSING FILE" in m for m in msgs)
