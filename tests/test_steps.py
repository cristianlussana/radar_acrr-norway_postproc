import os

import numpy as np

from acrr_norway import steps


def test_detect_step_and_no_false_alarm():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, 120)
    assert steps.detect(x) == []                          # pure noise: nothing
    y = x.copy()
    y[70:] += 0.6                                         # x1.8 step at month 70
    y[10:13] = np.nan
    found = steps.detect(y)
    assert len(found) == 1 and abs(found[0][0] - 70) <= 1 and found[0][1] > 0.4
    z = x.copy()
    z[40:52] += 0.8                                       # one-year episode: two steps
    idx = [f[0] for f in steps.detect(z)]
    assert any(abs(i - 40) <= 1 for i in idx) and any(abs(i - 52) <= 1 for i in idx)


def test_load_steps_merges_and_uses_kept_only(tmp_path):
    os.makedirs(tmp_path / "static")
    (tmp_path / "static" / "steps.csv").write_text(
        "radar,month,stat,ratio,t,kept\n"
        "nosta,202006,wet,1.5,8,1\nnosta,202007,heavy,1.6,9,1\n"
        "nosta,202105,wet,0.7,7,1\nnober,201409,inten,1.4,6.5,1\n"
        "nohur,201104,heavy,3.3,6.4,0\n")
    s = steps.load_steps(str(tmp_path))
    assert s == {"nosta": ["202006", "202105"], "nober": ["201409"]}


def test_confirm_rule():
    # two statistics agree within 2 months -> kept; weak single statistic -> rejected;
    # strong single statistic (t >= 10, >= x1.5) -> kept
    c = [(50, "wet", 0.4, 7.0), (51, "heavy", 0.9, 8.0), (90, "heavy", 0.5, 7.0), (120, "inten", 0.6, 12.0)]
    kept = {(m, s): k for m, s, _, _, k in steps.confirm(c)}
    assert kept[(50, "wet")] and kept[(51, "heavy")]
    assert not kept[(90, "heavy")]
    assert kept[(120, "inten")]


def test_candidates_inside_epochs_only():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 0.1, 120)
    a[60:] += 1.0                                         # change exactly at the epoch boundary
    eidx = np.r_[np.zeros(60, int), np.ones(60, int)]
    assert steps.candidates(a, a / 0.1, eidx) == []
    b = a.copy()
    b[90:] += 0.6                                         # real step inside the second epoch
    found = steps.candidates(b, b / 0.1, eidx)
    assert len(found) == 1 and abs(found[0][0] - 90) <= 1 and found[0][1] > 0.4
