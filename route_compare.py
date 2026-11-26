"""Route comparison and the pre-fixed selection rule for Phase 3.

Similarity metrics between two UTM polylines (corridor share, separation,
split/rejoin points) and the tie-band / winner-selection logic. Distances
use densified sample points (spacing <= step_m), so nearest distances
approximate point-to-segment distances to within about step_m / 2.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from route_search import Route

AGREE_SHARE = 0.90


def densify(x, y, step_m: float = 10.0):
    """Resample a polyline so consecutive samples are at most step_m apart.

    Each segment is split into ceil(len / step_m) equal pieces; zero-length
    segments are skipped. Returns (x, y, weights): the sample points
    (original vertices are kept) and per-point weights, where each point
    carries half the length of each adjacent piece, so the weights sum to
    the polyline's total length. A single-point route gets weight 0.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xs, ys, pl = [x[0]], [y[0]], [0.0]   # pl[i] = length of piece ending at sample i
    for i in range(len(x) - 1):
        d = float(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]))
        if d == 0.0:
            continue
        n = int(np.ceil(d / step_m))
        t = np.arange(1, n + 1) / n
        xs.extend(x[i] + t * (x[i + 1] - x[i]))
        ys.extend(y[i] + t * (y[i + 1] - y[i]))
        pl.extend([d / n] * n)
    pl = np.asarray(pl)
    w = np.zeros(len(pl))
    w[:-1] += pl[1:] / 2.0
    w[1:] += pl[1:] / 2.0
    return np.asarray(xs), np.asarray(ys), w


def _nearest(a: Route, b: Route, step_m: float = 10.0):
    ax, ay, aw = densify(a.x, a.y, step_m)
    bx, by, _ = densify(b.x, b.y, step_m)
    d, _ = cKDTree(np.column_stack([bx, by])).query(np.column_stack([ax, ay]))
    return ax, ay, aw, d


def corridor_share(a: Route, b: Route, radius_m: float = 250.0) -> float:
    """Share of a's length lying within radius_m of b."""
    _, _, w, d = _nearest(a, b)
    inside = d <= radius_m
    total = w.sum()
    if total <= 0.0:
        return 1.0 if inside.all() else 0.0
    return float(w[inside].sum() / total)


def _mean_nearest(w, d) -> float:
    return float(np.average(d, weights=w)) if w.sum() > 0 else float(d.mean())


def separation(a: Route, b: Route) -> tuple[float, float]:
    """(mean_m, max_m): mean of both directions' length-weighted mean nearest
    distances, and the Hausdorff distance (max over both directions)."""
    _, _, wa, da = _nearest(a, b)
    _, _, wb, db = _nearest(b, a)
    mean_m = 0.5 * (_mean_nearest(wa, da) + _mean_nearest(wb, db))
    return mean_m, float(max(da.max(), db.max()))


def split_points(a: Route, b: Route, radius_m: float = 250.0):
    """("split" | "rejoin", x, y) along a, in order of travel.

    "split" is the first sample of an outside-radius run that follows an
    inside run; "rejoin" is the first inside sample after an outside run.
    A route starting outside emits no split at the start.
    """
    ax, ay, _, d = _nearest(a, b)
    inside = d <= radius_m
    out = []
    for i in range(1, len(inside)):
        if inside[i - 1] and not inside[i]:
            out.append(("split", float(ax[i]), float(ay[i])))
        elif not inside[i - 1] and inside[i]:
            out.append(("rejoin", float(ax[i]), float(ay[i])))
    return out


def _good_time(t) -> bool:
    """A usable judged time: a finite number > 0."""
    return t is not None and math.isfinite(t) and t > 0.0


def endpoints_inside(a: Route, b: Route, radius_m: float = 250.0) -> tuple[bool, bool]:
    """(start_inside, end_inside): whether a's first and last points lie within
    radius_m of b (same densified distances as split_points)."""
    _, _, _, d = _nearest(a, b)
    return bool(d[0] <= radius_m), bool(d[-1] <= radius_m)


def distance_to_polyline(px, py, x, y) -> np.ndarray:
    """Exact horizontal distance from each point (px, py) to the polyline (x, y),
    the minimum over its segments of the point-to-segment distance."""
    px, py = np.asarray(px, float).ravel()[:, None], np.asarray(py, float).ravel()[:, None]
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if len(x) == 1:
        return np.hypot(px[:, 0] - x[0], py[:, 0] - y[0])
    x0, y0, dx, dy = x[:-1], y[:-1], np.diff(x), np.diff(y)
    L2 = dx * dx + dy * dy
    t = np.where(L2 > 0, ((px - x0) * dx + (py - y0) * dy) / np.where(L2 > 0, L2, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(px - (x0 + t * dx), py - (y0 + t * dy)).min(axis=1)


def routes_agree(a: Route, b: Route, ta_h: float, tb_h: float, band: float) -> bool:
    """Times within band (relative to the smaller) and both corridor shares >= 0.90.
    Never agrees unless both times are finite and > 0."""
    if not (_good_time(ta_h) and _good_time(tb_h)):
        return False
    if abs(ta_h - tb_h) / min(ta_h, tb_h) > band:
        return False
    return corridor_share(a, b) >= AGREE_SHARE and corridor_share(b, a) >= AGREE_SHARE


def tie_band(gap: float) -> float:
    """1% unless C16's search-vs-judge gap is >= 0.5%, then 2 x gap."""
    return 0.01 if gap < 0.005 else 2.0 * gap


def select_winner(incumbent: str, times_h: dict, challengers: list, band: float) -> str:
    """Try challengers in order; each replaces the current pick only if its
    time is below current * (1 - band). Challengers whose time is missing,
    None or not finite are skipped. Raises ValueError if the incumbent's time
    is missing, None or not finite."""
    t_inc = times_h.get(incumbent)
    if t_inc is None or not math.isfinite(t_inc):
        raise ValueError(f"incumbent {incumbent!r} has no finite judged time ({t_inc!r})")
    current = incumbent
    for c in challengers:
        t = times_h.get(c)
        if t is None or not math.isfinite(t):
            continue
        if t < times_h[current] * (1.0 - band):
            current = c
    return current

