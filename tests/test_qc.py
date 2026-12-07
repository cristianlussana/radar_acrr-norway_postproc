import numpy as np

from acrr_norway import io, qc


def test_frame_saturation():
    a = np.zeros((100, 100), np.float32)
    a[:30] = 1.0
    a[:5, :50] = io.LEVEL_MAX                     # 250 saturated of 3000 wet -> 8 %
    assert qc.frame_saturation_bad(qc.frame_stats(a))
    a[:5, :50] = 1.0
    a[0, :30] = io.LEVEL_MAX                      # 30 saturated: real storm core
    assert not qc.frame_saturation_bad(qc.frame_stats(a))


def test_frame_jump():
    s = [{"mean": 0.05, "wet_frac": 0.1}] * 3 + [{"mean": 2.0, "wet_frac": 0.9}] + \
        [{"mean": 0.06, "wet_frac": 0.1}] * 3
    assert qc.frame_jump_bad(s) == [False] * 3 + [True] + [False] * 3


def test_isolated_saturation_and_speckle():
    a = np.zeros((40, 40), np.float32)
    a[5, 5] = io.LEVEL_MAX                         # isolated
    a[20:26, 20:26] = 10.0
    a[22, 22] = io.LEVEL_MAX                       # inside a storm
    m = qc.isolated_saturation(a)
    assert m[5, 5] and not m[22, 22]
    wet = a >= 0.1
    wet[35, 35] = True                             # lone echo
    sp = qc.speckle(wet, wet, wet)
    assert sp[35, 35]                              # single pixel, even if persistent
    assert not sp[23, 23]
    wet[34, 35] = True
    sp = qc.speckle(wet, wet, wet)
    assert not sp[35, 35]                          # two pixels over three hours: kept
    w0 = np.zeros_like(wet)
    sp = qc.speckle(w0, wet, w0)
    assert sp[35, 35] and sp[5, 5] and not sp[23, 23]


def test_clutter_indices_separate_rain_and_clutter():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:200, 0:200]

    def rain(shift):
        r2 = (xx - 60 - shift) ** 2 + (yy - 100) ** 2
        return np.where(r2 < 50 ** 2, 2.0 * np.exp(-r2 / 2000) + 0.3 * rng.random((200, 200)), 0)

    clut = np.where(rng.random((200, 200)) < 0.35, rng.gamma(0.8, 3, (200, 200)), 0)
    c = np.zeros((200, 200)); c[:, 130:] = clut[:, 130:]
    a_prev = io.to_levels((rain(0) + c).astype(np.float32))
    a = io.to_levels((rain(20) + c).astype(np.float32))
    T, S = qc.clutter_indices(a, a_prev)
    ana = qc.anaprop_like(T, S)
    assert np.nanmedian(T[90:110, 70:90]) < 0.15 and np.nanmedian(S[90:110, 70:90]) < 0.3
    assert np.nanmedian(T[90:110, 160:180]) > 0.4 and np.nanmedian(S[90:110, 160:180]) > 0.8
    assert ana[90:110, 160:180].mean() > 0.9 and ana[90:110, 70:90].mean() < 0.05
    T0, S0 = qc.clutter_indices(a, None)
    assert np.isnan(S0).all() and np.isfinite(T0[90:110, 160:180]).all()
