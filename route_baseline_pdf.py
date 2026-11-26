"""Baseline A: the original PDF method, built as its strongest fair version.

Each pixel gets one direction-blind cost: the hours to cross it at the uphill
Tobler speed for the local slope magnitude s = |grad z| (so the cost of a
route is the same walked either way). Pixels steeper than max_slope_deg are
impassable. scikit-image's route_through_array then finds the cheapest
8-connected path (diagonals weighted by sqrt 2).

`pdf_route` returns None when there is no route; `last_failure` then holds
the reason (and is "" after a successful call).
"""
import math

import numpy as np
from skimage.graph import route_through_array

from route_search import Route, search_window, tobler_kmh
from terrain import DEM

last_failure: str = ""


def pdf_route(dem: DEM, start_rc: tuple[int, int], end_rc: tuple[int, int],
              margin_m: float = 5000.0, max_slope_deg: float = 45.0) -> Route | None:
    """Cheapest start -> end route under the PDF cost, or None (see `last_failure`)."""
    global last_failure
    last_failure = ""
    h, w = dem.z.shape
    start_rc, end_rc = tuple(int(v) for v in start_rc), tuple(int(v) for v in end_rc)
    for label, (r, c) in (("start", start_rc), ("end", end_rc)):
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(f"{label} pixel {(r, c)} is outside the grid ({h} x {w})")
    if start_rc == end_rc:
        raise ValueError("start and end are the same pixel")
    xres, yres = dem.res
    if xres != yres:
        raise ValueError(f"square pixels required, got {xres} x {yres} m")

    r0, r1, c0, c1 = search_window((h, w), start_rc, end_rc, math.ceil(margin_m / xres))
    zw = dem.z[r0:r1, c0:c1]
    # Gradients at the window border are one-sided (they ignore cells outside the window).
    gy, gx = np.gradient(zw, dem.y[r0:r1], dem.x[c0:c1])
    s = np.hypot(gx, gy)
    cost = (xres / 1000.0) / tobler_kmh(s)                       # hours per pixel
    cost[np.degrees(np.arctan(s)) > max_slope_deg] = -1.0        # impassable for scikit-image

    start, end = (start_rc[0] - r0, start_rc[1] - c0), (end_rc[0] - r0, end_rc[1] - c0)
    if cost[start] < 0 or cost[end] < 0:
        last_failure = f"start or end pixel is blocked (> {max_slope_deg:g}°)"
        return None
    try:
        path, total = route_through_array(cost, start, end, fully_connected=True, geometric=True)
    except ValueError:      # scikit-image 0.26 raises ValueError when the end is unreachable
        last_failure = "no path under the slope limit"
        return None

    p = np.array(path)
    rows, cols = p[:, 0] + r0, p[:, 1] + c0
    edge_hit = bool((r0 > 0 and (rows == r0).any()) or (r1 < h and (rows == r1 - 1).any())
                    or (c0 > 0 and (cols == c0).any()) or (c1 < w and (cols == c1 - 1).any()))
    return Route("A", dem.x[cols], dem.y[rows], float(total), edge_hit,
                 f"PDF method: route_through_array, uphill Tobler of the slope magnitude, "
                 f">{max_slope_deg:g}° blocked")
