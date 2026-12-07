import numpy as np

from acrr_norway import radars


def test_sites_inside_grid():
    xy = radars.site_xy()
    assert set(xy) == set(radars.CODES)
    for x, y in xy.values():   # composite grid: x -295..1258 km, y 6256..8124 km
        assert -295e3 < x < 1258e3 and 6256e3 < y < 8124e3


def test_azimuthal_reference_finds_sector_and_spoke():
    xc = np.arange(-200, 201) * 1000.0
    yc = np.arange(200, -201, -1) * 1000.0
    sites = {"r": (0.0, 0.0)}
    idx, dist, az, n_in = radars.nearest_radar(xc, yc, sites)
    assert idx[200, 200] == 0 and dist[200, 200] == 0
    assert abs(az[0, 200]) < 1e-3 or abs(az[0, 200] - 360) < 1e-3      # north
    assert abs(az[200, 400] - 90) < 1e-3                                # east
    rng = np.random.default_rng(1)
    f = (0.1 * (1 + 0.05 * rng.standard_normal(idx.shape))).astype(np.float32)
    sector = (az >= 100) & (az < 112)
    spoke = (az >= 200) & (az < 202)
    f[sector] = 0.03
    f[spoke] = 0.3
    valid = np.isfinite(dist)
    ref = radars.azimuthal_reference(f, valid, idx, dist, az, 1)
    ratio = f / ref
    far = dist > 20
    assert np.nanmedian(ratio[sector & far]) < 0.4
    assert np.nanmedian(ratio[spoke & far]) > 2.5
    normal = far & ~sector & ~spoke & (np.abs(az - 106) > 30) & (np.abs(az - 201) > 30)
    assert abs(np.nanmedian(ratio[normal]) - 1) < 0.05
