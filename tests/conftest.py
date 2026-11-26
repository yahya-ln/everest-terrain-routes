"""Test fixtures: project root on sys.path, and a synthetic-DEM factory."""
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio.transform
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from terrain import DEM  # noqa: E402


def _rand_dem(h, w, seed):
    """Smooth random relief on a ramp rising 8 m per pixel to the south and to the east (plain function, not a fixture)."""
    rng = np.random.default_rng(seed)
    return gaussian_filter(rng.normal(0, 40, (h, w)), 2) + np.add.outer(np.arange(h), np.arange(w)) * 8.0


def ring_wall(n=200, res=25.0, wall_r=1500.0, step=300.0, ramps_deg=(30.0, 150.0, 270.0)):
    """Dome summit inside a one-pixel 300 m cliff ring with three 100 m-wide ramps (plain function, not a fixture)."""
    r, c = np.mgrid[0:n, 0:n]; cy = cx = n // 2
    dist = np.hypot(r - cy, c - cx) * res
    bearing = np.degrees(np.arctan2(c - cx, cy - r)) % 360
    z = 3000.0 - 0.05 * dist                                   # gentle dome
    outside = dist > wall_r
    z[outside] -= step                                         # the cliff
    for b in ramps_deg:                                        # ramps: linear over 600 m
        gap = (np.abs((bearing - b + 180) % 360 - 180) * np.pi / 180 * dist <= 50) & \
              (dist > wall_r - 300) & (dist < wall_r + 300)
        z[gap] = 3000.0 - 0.05 * dist[gap] - step * (dist[gap] - (wall_r - 300)) / 600
    return z


def _dome(n, res=25.0, grade=0.05):
    """Gentle radial cone peaking at the centre pixel (n // 2, n // 2), falling `grade` m per m
    (plain function, not a fixture). Below Tobler's critical grade the fastest way up is radial."""
    r, c = np.mgrid[0:n, 0:n]; cy = cx = n // 2
    return 3000.0 - grade * np.hypot(r - cy, c - cx) * res


@pytest.fixture
def make_dem():
    def _make(z, res=25.0):
        z = np.asarray(z, float)
        t = rasterio.transform.from_origin(500_000.0, 3_100_000.0, res, res)
        return DEM(z=z, transform=t, crs="EPSG:32645")
    return _make


@pytest.fixture(scope="session")
def wide_build():
    """The enlarged map built once per session: (DEM, names of failed checks)."""
    from wide_dem import build_wide_dem
    return build_wide_dem()
