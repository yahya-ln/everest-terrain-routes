"""Analysis of the backward search tree (time_field.TimeField): flow and approach corridors.

Every reachable pixel p has one successor next(p), with hours[next(p)] < hours[p],
so the routes form a tree rooted at the target. Two ordered passes over that
tree give everything here:

- upstream_area: pixels in decreasing hours order, each adds its count to its
  successor's; the result is the number of routes through each pixel.
- crossing_steps: pixels in increasing hours order; a pixel inherits its
  successor's crossing, or becomes its own crossing if its step goes from
  outside the circle around the target to inside it. That is the route's
  last entry into the circle.

Labels follow geometry first: every pixel within radius_m of the target is
SUMMIT_AREA, reachable or not. Outside the circle, a pixel takes the corridor
of its route's last crossing if that is a trunk crossing, and DIRECT otherwise.

Unreachable pixels (hours = inf, next = -1, not the target) take no part in
flow: their upstream area is 0 and they have no crossing. Outside the circle
they are DIRECT; inside it they are SUMMIT_AREA.

A corridor's flow is the sum of its trunk crossings' upstream areas. That sum
can count inside-circle pixels whose routes leave the circle and re-enter it,
so it can exceed the number of pixels labelled with the corridor.

The compiled functions use numba's on-disk cache, keyed on this file's
modification time and size.
"""
import math
from dataclasses import dataclass
from dataclasses import field as dc_field

import numba
import numpy as np

from route_judge import STEEP_TERRAIN_DEG, terrain_slope_deg
from terrain import DEM
from time_field import TimeField

DIRECT = -1
SUMMIT_AREA = -2


@dataclass
class Corridors:
    label: np.ndarray            # int16 (h, w): corridor id >= 0, DIRECT or SUMMIT_AREA
    bearings_deg: list[float]    # flow-weighted circular mean bearing of each corridor, clockwise from north
    flow: list[int]              # sum of the upstream areas of each corridor's trunk crossings; ids by decreasing flow
    radius_m: float
    trunk_min: int               # least flow of a trunk crossing: ceil(trunk_frac * number of pixels)
    trunk_bearings_deg: list[list[float]] = dc_field(default_factory=list)   # per corridor: its trunk crossings' bearings


def _checked_tree(field: TimeField):
    """Flat hours and next, and the pixel order by increasing hours; checks that the tree descends."""
    hours = np.asarray(field.hours, dtype=np.float64)
    nxt = np.asarray(field.next_idx)
    if hours.ndim != 2 or nxt.shape != hours.shape:
        raise ValueError(f"hours {hours.shape} and next_idx {nxt.shape} must be the same 2-D shape")
    h, w = hours.shape
    tr, tc = (int(v) for v in field.target_rc)
    if not (0 <= tr < h and 0 <= tc < w):
        raise ValueError(f"target pixel {(tr, tc)} is outside the grid ({h} x {w})")
    hf = hours.ravel()
    nf = nxt.ravel().astype(np.int64)
    if nf.min(initial=-1) < -1 or nf.max(initial=-1) >= h * w:
        raise ValueError("next_idx holds an index outside the grid")
    has = nf >= 0
    if not np.all(hf[nf[has]] < hf[has]):
        raise ValueError("next_idx must lead to a pixel with strictly fewer hours")
    order = np.argsort(hf, kind="stable")
    return hf, nf, order, (h, w), (tr, tc)


@numba.njit(cache=True, error_model="numpy")
def _accumulate(hf, nf, order):
    n = hf.shape[0]
    flow = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if np.isfinite(hf[i]):
            flow[i] = 1
    for j in range(n - 1, -1, -1):          # decreasing hours: a pixel is complete before it is passed on
        p = order[j]
        q = nf[p]
        if q >= 0 and flow[p] > 0:
            flow[q] += flow[p]
    return flow


def upstream_area(field: TimeField) -> np.ndarray:
    """int64 (h, w): the number of pixels whose routes pass through each pixel, itself included (0 if unreachable)."""
    hf, nf, order, shape, _ = _checked_tree(field)
    return _accumulate(hf, nf, order).reshape(shape)


@numba.njit(cache=True, error_model="numpy")
def _propagate_crossings(hf, nf, order, inside):
    n = hf.shape[0]
    cross = np.full(n, -1, dtype=np.int64)
    for j in range(n):                      # increasing hours: next(p) is settled before p
        p = order[j]
        if not np.isfinite(hf[p]):
            break                           # the rest are unreachable
        q = nf[p]
        if q < 0:
            continue                        # the target
        if cross[q] >= 0:
            cross[p] = cross[q]
        elif inside[q] and not inside[p]:
            cross[p] = p
    return cross


def _inside(shape, target_rc, res_m, radius_m):
    """bool (h*w,): pixel centre within radius_m of the target pixel's centre."""
    h, w = shape
    tr, tc = target_rc
    r, c = np.divmod(np.arange(h * w, dtype=np.int64), w)
    return np.hypot((r - tr) * res_m, (c - tc) * res_m) <= radius_m


def crossing_steps(field: TimeField, radius_m: float = 500.0) -> np.ndarray:
    """int64 (h, w): flat index of the pixel p whose step p -> next(p) is the route's last
    outside -> inside crossing of the circle of radius_m around the target; -1 inside
    the circle and at unreachable pixels."""
    hf, nf, order, shape, trc = _checked_tree(field)
    inside = _inside(shape, trc, float(field.res_m), float(radius_m))
    cross = _propagate_crossings(hf, nf, order, inside)
    cross[inside] = -1
    return cross.reshape(shape)


def _circle_bearing_deg(p, q, w, target_rc, res_m, radius_m):
    """Bearing (deg, clockwise from north) of the point where segment p -> q meets the circle."""
    tr, tc = target_rc
    px, py = (p % w - tc) * res_m, (p // w - tr) * res_m       # metres east, metres south
    qx, qy = (q % w - tc) * res_m, (q // w - tr) * res_m
    dx, dy = qx - px, qy - py
    a = dx * dx + dy * dy                                       # |P + t D| = R, P outside, Q inside
    b = 2.0 * (px * dx + py * dy)
    c = px * px + py * py - radius_m * radius_m
    t = (-b - math.sqrt(max(b * b - 4.0 * a * c, 0.0))) / (2.0 * a)   # first root: t in (0, 1]
    t = min(max(t, 0.0), 1.0)
    x, y = px + t * dx, py + t * dy
    return math.degrees(math.atan2(x, -y)) % 360.0


def _circular_single_linkage(bearings_deg, radius_m, link_m):
    """Cluster ids for points on a circle: neighbours along the arc within link_m share a cluster."""
    m = len(bearings_deg)
    ids = np.zeros(m, dtype=np.int64)
    if m <= 1:
        return ids
    order = np.argsort(bearings_deg, kind="stable")
    b = np.radians(np.asarray(bearings_deg, dtype=np.float64)[order])
    gaps = np.diff(np.concatenate([b, [b[0] + 2 * np.pi]])) * radius_m   # gap i: point i to point i+1 (wrapping)
    breaks = np.flatnonzero(gaps > link_m)
    if breaks.size == 0:
        return ids                                                      # one cluster all round
    start = (breaks[-1] + 1) % m                                        # a cluster begins after a break
    cid = 0
    for k in range(m):
        i = (start + k) % m
        ids[order[i]] = cid
        if gaps[i] > link_m:
            cid += 1
    return ids


def find_corridors(field: TimeField, radius_m: float = 500.0, trunk_frac: float = 0.01,
                   link_m: float = 100.0) -> Corridors:
    """Label each pixel by the approach corridor its route last enters the circle through."""
    hf, nf, order, shape, trc = _checked_tree(field)
    h, w = shape
    res_m = float(field.res_m)
    radius_m = float(radius_m)
    flow = _accumulate(hf, nf, order)
    inside = _inside(shape, trc, res_m, radius_m)
    cross = _propagate_crossings(hf, nf, order, inside)
    cross[inside] = -1

    trunk_min = int(math.ceil(trunk_frac * (h * w)))
    cand = np.flatnonzero(cross == np.arange(h * w))                 # the crossing pixels themselves
    trunks = cand[flow[cand] >= trunk_min]
    tb = [_circle_bearing_deg(int(p), int(nf[p]), w, trc, res_m, radius_m) for p in trunks]
    cl = _circular_single_linkage(tb, radius_m, link_m)

    n_cl = int(cl.max()) + 1 if len(trunks) else 0
    tb = np.asarray(tb, dtype=np.float64)
    tf = flow[trunks]
    sums = []
    for k in range(n_cl):
        sel = cl == k
        wgt = tf[sel].astype(np.float64)
        rad = np.radians(tb[sel])
        mean = math.degrees(math.atan2(float(np.sum(wgt * np.sin(rad))),
                                       float(np.sum(wgt * np.cos(rad))))) % 360.0
        sums.append((int(tf[sel].sum()), mean, k))
    sums.sort(key=lambda s: (-s[0], s[1]))                              # decreasing flow; ties by bearing
    new_id = np.empty(n_cl, dtype=np.int64)
    for rank, (_, _, k) in enumerate(sums):
        new_id[k] = rank

    trunk_id = np.full(h * w, DIRECT, dtype=np.int64)                  # cluster of each trunk crossing pixel
    trunk_id[trunks] = new_id[cl] if n_cl else DIRECT
    label = np.full(h * w, DIRECT, dtype=np.int16)
    has = cross >= 0
    label[has] = trunk_id[cross[has]]                                 # unreachable pixels have no crossing: DIRECT
    label[inside] = SUMMIT_AREA                                         # geometry decides, reachable or not
    return Corridors(label=label.reshape(shape), bearings_deg=[s[1] for s in sums],
                     flow=[s[0] for s in sums], radius_m=radius_m, trunk_min=trunk_min,
                     trunk_bearings_deg=[sorted(float(b) for b in tb[cl == k]) for _, _, k in sums])


# ---- steep share ------------------------------------------------------------------------

_STEP_M = 1.0                       # route_judge.judge's resampling step
_MAX_MIDPOINTS = 2_000_000          # midpoints evaluated at once (about 0.7 GB of temporaries at 5M)


@numba.njit(cache=True, error_model="numpy")
def _accumulate_steep(hf, nf, order, step_len, step_steep):
    n = hf.shape[0]
    length = np.zeros(n, dtype=np.float64)
    steep = np.zeros(n, dtype=np.float64)
    for j in range(n):                      # increasing hours: next(p) is complete before p
        p = order[j]
        if not np.isfinite(hf[p]):
            break
        q = nf[p]
        if q < 0:
            continue                        # the target: 0 and 0
        length[p] = length[q] + step_len[p]
        steep[p] = steep[q] + step_steep[p]
    return length, steep


def steep_share_field(dem: DEM, field: TimeField) -> np.ndarray:
    """float32 (h, w): share of each pixel's route (horizontal length) on terrain steeper than 45 degrees.

    Each tree step p -> next(p) is split into ceil(len / 1 m) equal sub-steps, as
    route_judge.judge does for the polyline through pixel centres, and
    route_judge.terrain_slope_deg is evaluated at the sub-step midpoints. Length and
    steep length accumulate along the tree. 0 at the target; NaN at unreachable pixels.
    """
    hf, nf, order, (h, w), _ = _checked_tree(field)
    if dem.z.shape != (h, w):
        raise ValueError(f"dem {dem.z.shape} and field {(h, w)} differ in shape")
    px_all, py_all = np.tile(dem.x, h), np.repeat(dem.y, w)           # flat row-major pixel centres
    p_idx = np.flatnonzero(nf >= 0)
    q_idx = nf[p_idx]
    x0, y0, x1, y1 = px_all[p_idx], py_all[p_idx], px_all[q_idx], py_all[q_idx]
    seg = np.hypot(x1 - x0, y1 - y0)
    n_sub = np.ceil(seg / _STEP_M).astype(np.int64)                   # the judge's split of each segment
    del px_all, py_all, q_idx

    step_len = np.zeros(h * w)
    step_steep = np.zeros(h * w)
    step_len[p_idx] = seg
    ends = np.cumsum(n_sub)
    lo = 0
    while lo < len(p_idx):
        hi = int(np.searchsorted(ends, (ends[lo - 1] if lo else 0) + _MAX_MIDPOINTS, side="right"))
        hi = max(hi, lo + 1)
        n = n_sub[lo:hi]
        total = int(n.sum())
        owner = np.repeat(np.arange(lo, hi), n)
        first = np.cumsum(n) - n
        k = np.arange(total) - np.repeat(first, n)                    # sub-step index within its segment
        t = (k + 0.5) / n_sub[owner]
        mx = x0[owner] + t * (x1[owner] - x0[owner])
        my = y0[owner] + t * (y1[owner] - y0[owner])
        steep = terrain_slope_deg(dem, mx, my) > STEEP_TERRAIN_DEG
        cnt = np.bincount(owner[steep] - lo, minlength=hi - lo)
        step_steep[p_idx[lo:hi]] = cnt * (seg[lo:hi] / n)
        lo = hi

    length, steep_len = _accumulate_steep(hf, nf, order, step_len, step_steep)
    share = np.full(h * w, np.nan, dtype=np.float32)
    ok = np.isfinite(hf)
    pos = ok & (length > 0)
    share[ok] = 0.0
    share[pos] = (steep_len[pos] / length[pos]).astype(np.float32)
    return share.reshape(h, w)
