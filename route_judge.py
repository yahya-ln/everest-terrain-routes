"""Independent referee: re-times any UTM polyline on the DEM with Tobler's
hiking function. Shares no code with the route search, so a search bug
cannot hide itself. The polyline is resampled at <= step_m horizontal steps
and each step is timed with its own signed grade.

Two steepness measures are reported, because Tobler only sees the grade in
the direction of travel: a traverse across a steep face can be fast.
- max_grade_25m_deg: the steepest grade along the route over any 25 m.
- steep_terrain_share: the share of horizontal length crossing terrain whose
  full slope (the gradient magnitude of the same bilinear surface) exceeds
  STEEP_TERRAIN_DEG, whatever the direction of travel. It is sampled at the
  midpoint of every resampled step and weighted by the step's length; a
  midpoint exactly on a cell boundary uses the cell to its east/south.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from terrain import DEM

STEEP_TERRAIN_DEG = 45.0   # the PDF's impassable-slope limit, reused as the exposure threshold


def tobler_kmh(s):
    """Walking speed (km/h) on signed grade s = dz/dd in the direction of travel."""
    return 6.0 * np.exp(-3.5 * np.abs(s + 0.05))


@dataclass
class RouteStats:
    time_h: float
    length_m: float
    length_3d_m: float
    ascent_m: float
    descent_m: float
    max_grade_25m_deg: float
    steep_terrain_share: float    # 0-1, of horizontal length; see the module docstring


def _resample(dem: DEM, x, y, step_m: float):
    """(px, py, vertex_index): the polyline resampled at <= step_m, and the
    sample index of every input vertex. Raises ValueError for bad input."""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if len(x) != len(y):
        raise ValueError(f"x and y have different lengths ({len(x)} vs {len(y)})")
    if len(x) == 0:
        raise ValueError("route is empty")
    tol = 1e-6
    if (x.min() < dem.x[0] - tol or x.max() > dem.x[-1] + tol
            or y.min() < dem.y[-1] - tol or y.max() > dem.y[0] + tol):
        raise ValueError("route has vertices outside the grid (pixel-centre extent)")

    # each non-empty segment gets ceil(len/step) equal steps
    px, py, vidx = [x[0]], [y[0]], [0]
    for x0, y0, x1, y1 in zip(x[:-1], y[:-1], x[1:], y[1:]):
        n = math.ceil(math.hypot(x1 - x0, y1 - y0) / step_m)
        if n > 0:
            t = np.arange(1, n + 1) / n
            px.extend(x0 + t * (x1 - x0))
            py.extend(y0 + t * (y1 - y0))
        vidx.append(len(px) - 1)
    return np.array(px), np.array(py), np.array(vidx)


def _heights(dem: DEM, px, py):
    """Bilinear heights (relative to the DEM minimum) at the samples."""
    f = RegularGridInterpolator((dem.y[::-1], dem.x), dem.z[::-1] - dem.z.min(), method="linear",
                                bounds_error=False, fill_value=np.nan)
    z = f(np.column_stack([py, px]))
    if not np.all(np.isfinite(z)):
        # The interpolator fills NaN outside the pixel-centre extent, which the
        # 1e-6 m bounds tolerance above can still let through; the DEM may hold NaN too.
        raise ValueError(f"{int(np.count_nonzero(~np.isfinite(z)))} sampled height(s) are "
                         f"outside the grid or NaN; the route cannot be timed")
    return z


def _step_hours(px, py, z):
    dd = np.hypot(np.diff(px), np.diff(py))
    return dd, np.diff(z), dd / (tobler_kmh(np.diff(z) / dd) * 1000.0)


def terrain_slope_deg(dem: DEM, px, py):
    """Full slope (degrees) of the bilinear surface at UTM points: the
    gradient magnitude inside the cell holding each point (east/south cell on
    a boundary)."""
    px, py = np.asarray(px, float), np.asarray(py, float)
    dx, dy = dem.res
    nr, nc = dem.z.shape
    fc, fr = (px - dem.x[0]) / dx, (dem.y[0] - py) / dy       # rows run southward
    c = np.clip(np.floor(fc).astype(int), 0, nc - 2)
    r = np.clip(np.floor(fr).astype(int), 0, nr - 2)
    u, v = fc - c, fr - r
    z00, z01 = dem.z[r, c], dem.z[r, c + 1]
    z10, z11 = dem.z[r + 1, c], dem.z[r + 1, c + 1]
    gx = ((1 - v) * (z01 - z00) + v * (z11 - z10)) / dx
    gy = -((1 - u) * (z10 - z00) + u * (z11 - z01)) / dy       # northward
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def judge(dem: DEM, x, y, step_m: float = 1.0) -> RouteStats:
    px, py, _ = _resample(dem, x, y, step_m)
    if len(px) < 2:
        return RouteStats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    z = _heights(dem, px, py)
    dd, dz, dt = _step_hours(px, py, z)
    time_h = float(np.sum(dt))

    d = np.concatenate([[0.0], np.cumsum(dd)])
    j = np.searchsorted(d, d + 25.0, side="left")   # first sample >= 25 m ahead
    ok = j < len(d)
    if ok.any():
        i, jj = np.nonzero(ok)[0], j[ok]
        grade = np.abs(z[jj] - z[i]) / (d[jj] - d[i])
    else:                                      # route shorter than 25 m
        grade = np.array([abs(z[-1] - z[0]) / d[-1]])

    mid = terrain_slope_deg(dem, (px[:-1] + px[1:]) / 2, (py[:-1] + py[1:]) / 2)
    steep = float(dd[mid > STEEP_TERRAIN_DEG].sum() / d[-1])
    return RouteStats(time_h, float(d[-1]), float(np.sum(np.hypot(dd, dz))),
                      float(dz[dz > 0].sum()), float(abs(dz[dz < 0].sum())),
                      float(np.degrees(np.arctan(grade.max()))), steep)


def judge_profile(dem: DEM, x, y, step_m: float = 1.0) -> np.ndarray:
    """Judged hours from the start to each input vertex, from one sampling
    pass identical to judge's (the last value is judge's time_h)."""
    px, py, vidx = _resample(dem, x, y, step_m)
    if len(px) < 2:
        return np.zeros(len(vidx))
    _, _, dt = _step_hours(px, py, _heights(dem, px, py))
    return np.concatenate([[0.0], np.cumsum(dt)])[vidx]
