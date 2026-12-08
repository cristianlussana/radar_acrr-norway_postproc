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


def test_load_steps_merges(tmp_path):
    import os
    os.makedirs(tmp_path / "static")
    (tmp_path / "static" / "steps.csv").write_text(
        "radar,month,stat,ratio,t\nnosta,202006,wet,1.5,8\nnosta,202007,heavy,1.6,9\n"
        "nosta,202105,wet,0.7,7\nnober,201409,inten,1.4,6.5\n")
    s = steps.load_steps(str(tmp_path))
    assert s == {"nosta": ["202006", "202105"], "nober": ["201409"]}
