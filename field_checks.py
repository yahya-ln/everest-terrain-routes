"""Checks on the search results.

- judge_sample: re-time sampled routes with the independent route_judge.
- touches_edge, shrink_reach_m, edge_limited: where the finite map's edge can
  distort the times. A route that visits the outermost ring may have been
  cut short by the edge; a rerun on the map shrunk by a border shows how far
  in from the edge that cutting reaches; expansion_changed, a rerun on a larger
  map, finds routes that would leave the map, which the shrink test can miss.
- heading_agreement: a 48-heading run against the 64-heading run.

A pixel's distance from the map edge is its pixel distance to the nearest
outermost row or column, times res_m: min(r, c, h-1-r, w-1-c) * res_m, so
the edge pixels themselves are at 0 m.

The compiled function uses numba's on-disk cache, keyed on this file's
modification time and size.
"""
import math
from dataclasses import dataclass

import numba
import numpy as np

from field_analysis import DIRECT, SUMMIT_AREA, Corridors, TimeField, _checked_tree
from route_judge import judge
from terrain import DEM
from time_field import route_rc

TIME_TOL_REL = 0.02
TIME_TOL_ABS_H = 0.01
STEEP_TOL = 0.01
EDGE_CHANGE_REL = 0.01          # shrunk-map rerun: a time that moved by more than 1% has changed
HEADING_TIME_REL = 0.01         # 48 vs 64: times agree within 1%
MATCH_ARC_M = 100.0             # 48 vs 64: corridors match only within this arc of the corridor circle
                                # (the corridors' own linkage distance; 100 m on 500 m = 11.46 deg)


@dataclass
class JudgeRow:
    rc: tuple[int, int]
    search_h: float
    judged_h: float
    steep_field: float
    steep_judge: float
    ok: bool
    detail: str


def judge_sample(dem: DEM, field: TimeField, steep: np.ndarray, n: int = 1000, seed: int = 0,
                 extra_rc=()) -> list[JudgeRow]:
    """Judge n distinct random reachable non-target pixels (np.random.default_rng(seed), uniform
    without replacement), then the extra_rc pixels in order."""
    h, w = field.hours.shape
    tr, tc = (int(v) for v in field.target_rc)
    eligible = np.flatnonzero(np.isfinite(field.hours.ravel()))
    eligible = eligible[eligible != tr * w + tc]
    n = min(int(n), len(eligible))
    pick = np.random.default_rng(seed).choice(eligible, size=n, replace=False) if n > 0 else []
    rcs = [(int(i) // w, int(i) % w) for i in pick] + [(int(r), int(c)) for r, c in extra_rc]
    return [_judge_one(dem, field, steep, rc) for rc in rcs]


def _judge_one(dem, field, steep, rc) -> JudgeRow:
    try:
        rows, cols = route_rc(field, rc)
    except (ValueError, RuntimeError) as e:          # off-grid, unreachable, cyclic or not ending at the target
        return JudgeRow(tuple(rc), float(field.hours[rc]) if _on_grid(field, rc) else float("nan"),
                        float("nan"), float("nan"), float("nan"), False, f"route: {e}")
    search_h = float(field.hours[rc])
    steep_field = float(steep[rc])
    problems = []
    if (int(rows[0]), int(cols[0])) != tuple(rc) or (int(rows[-1]), int(cols[-1])) != tuple(field.target_rc):
        problems.append(f"route does not run from {rc} to the target {tuple(field.target_rc)}")
    stats = judge(dem, dem.x[cols], dem.y[rows])
    if not (math.isfinite(search_h) and math.isfinite(stats.time_h)):
        problems.append(f"time: non-finite (search {search_h} h, judged {stats.time_h} h)")
    elif abs(search_h - stats.time_h) > max(TIME_TOL_REL * stats.time_h, TIME_TOL_ABS_H):
        problems.append(f"time: search {search_h:.4f} h vs judged {stats.time_h:.4f} h")
    if not abs(steep_field - stats.steep_terrain_share) <= STEEP_TOL:
        problems.append(f"steep share: field {steep_field:.4f} vs judge {stats.steep_terrain_share:.4f}")
    return JudgeRow(tuple(rc), search_h, float(stats.time_h), steep_field, float(stats.steep_terrain_share),
                    not problems, "; ".join(problems) if problems else "ok")


def _on_grid(field, rc) -> bool:
    h, w = field.hours.shape
    return 0 <= rc[0] < h and 0 <= rc[1] < w


# ---- edge reach and the edge-limited mask -----------------------------------------------

def _edge_distance_m(shape, res_m) -> np.ndarray:
    """float64 (h, w): min(r, c, h-1-r, w-1-c) * res_m, 0 on the outermost ring."""
    h, w = shape
    r = np.arange(h)
    c = np.arange(w)
    return np.minimum.outer(np.minimum(r, h - 1 - r), np.minimum(c, w - 1 - c)) * float(res_m)


@numba.njit(cache=True, error_model="numpy")
def _propagate_touch(hf, nf, order, on_ring):
    n = hf.shape[0]
    touch = np.ones(n, dtype=np.bool_)       # unreachable pixels stay True: their routes are unknown
    for j in range(n):                      # increasing hours: next(p) is settled before p
        p = order[j]
        if not np.isfinite(hf[p]):
            break                           # the rest are unreachable
        q = nf[p]
        if q < 0:
            touch[p] = on_ring[p]           # the target
        else:
            touch[p] = on_ring[p] or touch[q]
    return touch


def touches_edge(field: TimeField) -> np.ndarray:
    """bool (h, w): True if the pixel's route, the pixel itself included, visits row 0 or h-1,
    or column 0 or w-1. Propagated along the tree in increasing hours order:
    t[p] = on_ring[p] or t[next(p)]. Unreachable pixels are True, conservatively."""
    hf, nf, order, shape, _ = _checked_tree(field)
    on_ring = (_edge_distance_m(shape, 1.0) == 0).ravel()
    return _propagate_touch(hf, nf, order, on_ring).reshape(shape)


def shrink_reach_m(full: TimeField, shrunk: TimeField, border_px: int) -> float:
    """Largest distance (m) from the shrunk grid's edge of a shrunk pixel whose time changed; 0.0 if none.

    shrunk must have been computed on z[b:-b, b:-b] with the same target, shifted by b. A shrunk
    pixel (r, c) lies min(r, c, h-1-r, w-1-c) * res_m from the shrunk grid's edge, so the edge
    pixels are at 0 m. Its time has changed if |shrunk - full| / full > 1%, or if it is
    non-finite while the full time is finite. A pixel unreachable in both runs has not changed.
    The target (full time 0) is skipped.
    """
    b = int(border_px)
    if b <= 0:
        raise ValueError(f"border_px must be > 0, got {border_px}")
    ref_all = np.asarray(full.hours, dtype=np.float64)
    hs = np.asarray(shrunk.hours, dtype=np.float64)
    h, w = ref_all.shape
    if hs.shape != (h - 2 * b, w - 2 * b):
        raise ValueError(f"shrunk grid {hs.shape} is not the full grid {(h, w)} less a {b}-px border")
    ft = tuple(int(v) for v in full.target_rc)
    st = tuple(int(v) for v in shrunk.target_rc)
    if st != (ft[0] - b, ft[1] - b):
        raise ValueError(f"shrunk target {st} is not the full target {ft} shifted by {b} px")
    if float(shrunk.res_m) != float(full.res_m):
        raise ValueError(f"res_m differs: full {full.res_m}, shrunk {shrunk.res_m}")
    ref = ref_all[b:h - b, b:w - b]
    fin = np.isfinite(ref) & (ref > 0)
    changed = np.zeros(hs.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        # written as "not within 1%" so that an inf or nan shrunk time counts as changed
        changed[fin] = ~(np.abs(hs[fin] - ref[fin]) <= EDGE_CHANGE_REL * ref[fin])
    if not changed.any():
        return 0.0
    return float(_edge_distance_m(hs.shape, shrunk.res_m)[changed].max())


def expansion_changed(full: TimeField, expanded: TimeField, offset_rc) -> np.ndarray:
    """bool on full's grid: pixels whose time changed on an expanded map (the expansion test).

    expanded must have been computed on a larger grid holding full's at offset_rc = (row, col)
    of full's pixel (0, 0), with the same heights there and the same target, shifted. A pixel has
    changed if |expanded - full| / full > 1% (EDGE_CHANGE_REL, the tie band), or if it is finite
    in the expanded run while the full time is not. The target is never changed. The shrink test
    removes terrain and so finds routes that use the edge band; this test adds terrain and finds
    routes that would leave the map, including ones whose best in-map route never touches its edge.
    """
    r0, c0 = (int(v) for v in offset_rc)
    ref = np.asarray(full.hours, dtype=np.float64)
    he = np.asarray(expanded.hours, dtype=np.float64)
    h, w = ref.shape
    if r0 < 0 or c0 < 0 or r0 + h > he.shape[0] or c0 + w > he.shape[1]:
        raise ValueError(f"the expanded grid {he.shape} does not hold the full grid {(h, w)} at {(r0, c0)}")
    ft = tuple(int(v) for v in full.target_rc)
    et = tuple(int(v) for v in expanded.target_rc)
    if et != (ft[0] + r0, ft[1] + c0):
        raise ValueError(f"expanded target {et} is not the full target {ft} shifted by {(r0, c0)}")
    if float(expanded.res_m) != float(full.res_m):
        raise ValueError(f"res_m differs: full {full.res_m}, expanded {expanded.res_m}")
    ex = he[r0:r0 + h, c0:c0 + w]
    changed = np.zeros((h, w), dtype=bool)
    fin = np.isfinite(ref) & (ref > 0)
    with np.errstate(invalid="ignore"):
        changed[fin] = ~(np.abs(ex[fin] - ref[fin]) <= EDGE_CHANGE_REL * ref[fin])
    changed |= ~np.isfinite(ref) & np.isfinite(ex)
    changed[ft] = False
    return changed


def edge_limited(field: TimeField, reach_m: float) -> np.ndarray:
    """bool (h, w): touches_edge(field), or within reach_m of the map edge, i.e.
    min(r, c, h-1-r, w-1-c) * res_m <= reach_m."""
    reach_m = float(reach_m)
    if not reach_m >= 0:
        raise ValueError(f"reach_m must be >= 0, got {reach_m}")
    return touches_edge(field) | (_edge_distance_m(field.hours.shape, field.res_m) <= reach_m)


# ---- 48 vs 64 headings ------------------------------------------------------------------

_NO_MATCH = -32768                  # a mapped label that no 64 pixel carries


def _circ_dist_deg(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def match_corridors(b48, b64, max_deg):
    """One-to-one matching of 48-heading corridors to 64-heading ones by bearing.

    Pairs are taken closest first (circular distance; ties by 48 id, then 64 id), each corridor
    at most once, and only within max_deg. Returns (matching, unmatched64, split):
    matching {48 id: 64 id or None}; unmatched64, the 64 ids no 48 corridor took; split
    {64 id: [48 ids]} for each 64 corridor that two or more 48 corridors lie within max_deg of
    (only the nearest of them is matched to it)."""
    pairs = sorted((_circ_dist_deg(float(a), float(b)), i, j)
                   for i, a in enumerate(b48) for j, b in enumerate(b64))
    matching = {i: None for i in range(len(b48))}
    taken = set()
    near = {}
    for d, i, j in pairs:
        if d > max_deg:
            break
        near.setdefault(j, []).append(i)
        if matching[i] is None and j not in taken:
            matching[i] = j
            taken.add(j)
    split = {j: sorted(v) for j, v in sorted(near.items()) if len(v) > 1}
    return matching, [j for j in range(len(b64)) if j not in taken], split


def heading_agreement(f64: TimeField, f48: TimeField, c64: Corridors, c48: Corridors,
                      mask: np.ndarray) -> dict:
    """Agreement of a 48-heading run with the 64-heading run over the pixels not in mask.

    The compared pixels are ~mask, the target excluded, with at least one time finite. A pixel
    unreachable in both runs agrees and is not compared; one finite in one run and not in the
    other is compared and disagrees on both time (relative gap inf) and corridor.
    - time_share: share of them with |t48 - t64| / t64 <= 1%; worst_rel: the largest such ratio.
    - n_time_ok, n_corridor_ok: the counts behind the two shares.
    - n_finiteness_mismatch: the compared pixels finite in one run only.
    - matching: each 48 corridor id -> a 64 corridor id, one to one, closest bearings first,
      only within MATCH_ARC_M of arc on the corridor circle (match_corridors); a 48 corridor
      left without one maps to None and its pixels disagree. DIRECT and SUMMIT_AREA match only
      themselves.
    - unmatched48, unmatched64: the corridor ids of each run left without a partner;
      split: {64 id: [48 ids]} where several 48 corridors lie within range of one 64 corridor.
    - match_max_deg: the angular limit, degrees(MATCH_ARC_M / c64.radius_m).
    - corridor_share: share of compared pixels whose 48 label, mapped, equals their 64 label.
    - n_compared: the number of compared pixels. With none, the shares and worst_rel are NaN.
    """
    t64 = np.asarray(f64.hours, dtype=np.float64)
    t48 = np.asarray(f48.hours, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    shapes = {t64.shape, t48.shape, mask.shape, c64.label.shape, c48.label.shape}
    if len(shapes) != 1:
        raise ValueError(f"fields, corridors and mask differ in shape: {sorted(shapes)}")
    tgt = tuple(int(v) for v in f64.target_rc)
    if tuple(int(v) for v in f48.target_rc) != tgt:
        raise ValueError(f"targets differ: 64 {tgt}, 48 {tuple(f48.target_rc)}")

    max_deg = math.degrees(MATCH_ARC_M / float(c64.radius_m))
    pairs, unmatched64, split = match_corridors(c48.bearings_deg, c64.bearings_deg, max_deg)
    matching = {DIRECT: DIRECT, SUMMIT_AREA: SUMMIT_AREA, **pairs}
    match_info = {"unmatched48": [i for i, j in pairs.items() if j is None], "unmatched64": unmatched64,
                  "split": split, "match_max_deg": max_deg}

    fin64, fin48 = np.isfinite(t64), np.isfinite(t48)
    cmp = ~mask & (fin64 | fin48)
    cmp[tgt] = False
    n = int(cmp.sum())
    if n == 0:
        return {"time_share": math.nan, "worst_rel": math.nan, "corridor_share": math.nan,
                "matching": matching, "n_compared": 0, "n_time_ok": 0, "n_corridor_ok": 0,
                "n_finiteness_mismatch": 0, **match_info}
    both = (fin64 & fin48)[cmp]                         # per compared pixel: both times finite
    a, b = t64[cmp], t48[cmp]
    rel = np.full(n, np.inf)
    rel[both] = np.abs(b[both] - a[both]) / a[both]

    n48 = len(c48.bearings_deg)
    lo = min(DIRECT, SUMMIT_AREA)
    lut = np.full(n48 - lo, _NO_MATCH, dtype=np.int64)          # lut[label - lo] = mapped label
    for k, v in matching.items():
        lut[k - lo] = _NO_MATCH if v is None else v
    l48 = c48.label[cmp].astype(np.int64)
    if l48.min() < lo or l48.max() >= n48:
        raise ValueError(f"c48.label holds ids outside [{lo}, {n48 - 1}]")
    mapped = lut[l48 - lo]
    same = (mapped == c64.label[cmp]) & both
    time_ok = rel <= HEADING_TIME_REL
    return {"time_share": float(np.mean(time_ok)), "worst_rel": float(rel.max()),
            "corridor_share": float(np.mean(same)), "matching": matching,
            "n_compared": n, "n_time_ok": int(time_ok.sum()), "n_corridor_ok": int(same.sum()),
            "n_finiteness_mismatch": int(n - both.sum()), **match_info}
