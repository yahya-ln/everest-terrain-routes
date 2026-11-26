"""Phase 4: the fastest walking time and route to the summit from every pixel of the wide map.

Steps (run), each failure appended to `failures`:
  1. The wide map's build checks, and its agreement with data/everest.tif on the
     shared pixels (at most OVERLAP_TOL_M).
  2. Phase 3 agreement: Phase 3's start (the site "Nepal Base Camp" on the base
     grid) and summit (argmax of the base map), Phase 3's search window on the
     base grid shifted onto the wide grid, and one backward search on that
     window: its time at the start must equal Phase 3's C64 time within
     PHASE3_TOL_H. The whole-map time from the same pixel is reported; if it is
     lower by more than PHASE3_TOL_H that is a finding, not a failure.
  3. The 64-heading field on the whole wide map, its corridors, upstream areas
     and steep shares.
  4. The 48-heading field (freed after step 6).
  5. The rerun on the map shrunk by SHRINK_PX: D, the reach observed in that
     test, and the edge-limited mask. Then the expansion test: a rerun on a larger
     map (wide_dem.EXPAND_BOX, the wide heights kept on the shared pixels); every
     pixel whose time changes by more than 1% there is edge-limited too. Either
     base camp being edge-limited is a failure.
  6. 48 vs 64 headings over the pixels that are not edge-limited.
  7. The independent judge on JUDGE_N random pixels (seed JUDGE_SEED) and the
     named sites.
Only if every check passes are the outputs written: staged in STAGE_DIR and
published as one unit (publishing.publish; the previous run is kept in
PREVIOUS_DIR).

Outputs (all rasters on the wide grid, its transform and crs):
  data/everest_wide.tif       the wide DEM (phase1_terrain.write_dem)
  data/phase4/hours.tif       float64 hours to the summit; inf where unreachable
                              (stored as IEEE inf, no nodata value), so a value
                              read back equals the search's exactly
  data/phase4/corridor.tif    int16 corridor id >= 0, -1 direct, -2 summit area; tags
                              corridor_<id>_bearing_deg and corridor_<id>_name (if named)
  data/phase4/edge_limited.tif  uint8 1 = edge-limited
  data/phase4/steep_share.tif float32 share of the route on terrain > 45 deg; NaN unreachable
  data/phase4/next.npy        int32 flat row-major index of each pixel's next pixel (-1: none)
  data/phase4/results.csv     one row per named site: name, lat, lon, row, col (wide grid),
                              hours, corridor (id), length_km, steep_share, edge_limited (1/0)
  data/phase4/results.md      the checks, corridors, sites and measurements
  figures/phase4_*.png        the two maps (phase4_figures)

    python phase4_map.py                  # tests, then the whole pipeline
    python phase4_map.py --from LAT LON   # the published route from a point
"""
import argparse
import csv
import math
import shutil
import sys
import time

import numpy as np
import pytest
import rasterio

import phase3_route
import publishing
from field_analysis import DIRECT, SUMMIT_AREA, find_corridors, steep_share_field, upstream_area
from field_checks import (MATCH_ARC_M, _edge_distance_m, edge_limited, expansion_changed, heading_agreement,
                          judge_sample, shrink_reach_m)
from phase1_terrain import write_dem
from phase4_figures import plot_arrival_sides, plot_hours_to_summit
from phase4_sites import named_sites
from publishing import RollbackFailed  # noqa: F401  (re-exported; publish raises it)
from real_route import validate_waypoints
from route_search import Route, search_window
from terrain import DEM, FIG_DIR, ROOT, load_dem, to_utm
from time_field import TimeField, route_rc, time_to_target
from wide_dem import (EXPAND_BOX, WIDE_BOX, WIDE_DEM_PATH, base_offset_rc, build_expanded_dem,
                      build_wide_dem, embed_wide, overlap_max_diff_m)

PHASE3_C64_HOURS = 6.752325        # Phase 3's C64 search time, Base Camp pixel to summit (h)
PHASE3_TOL_H = 1e-5
PHASE3_MARGIN_PX = 200             # Phase 3's window: endpoints' bounding box + 5000 m
SHRINK_PX = 80                     # the edge check's border: 2000 m
OUT_DIR = ROOT / "data" / "phase4"
STAGE_DIR = ROOT / ".phase4_staging"
PREVIOUS_DIR = ROOT / ".phase4_previous"
FIGURES = ("phase4_hours_to_summit.png", "phase4_arrival_sides.png")

OVERLAP_TOL_M = 0.001
N_DIRS = 64
CHECK_DIRS = 48
CORRIDOR_RADIUS_M = 500.0          # the three fixed corridor parameters: never tuned
TRUNK_FRAC = 0.01
LINK_M = 100.0
JUDGE_N = 1000
JUDGE_SEED = 0
TIME_SHARE_MIN = 0.99              # 48 vs 64: times within 1% at >= 99% of pixels
CORRIDOR_SHARE_MIN = 0.95          # ... and the same corridor at >= 95%
MEMORY_TARGET_GB = 3.0             # flagged when exceeded, not a failure
NEPAL_BC = "Nepal Base Camp"
BASE_CAMPS = (NEPAL_BC, "Tibet Base Camp")

# Corridor names, {bearing (deg): name}: the terrain feature each corridor's trunk climbs,
# judged from figures/phase4_arrival_sides.png and the DEM. A name goes to the corridor
# whose bearing is nearest, if within NAME_MATCH_DEG. Labels only: no label array depends on them.
CORRIDOR_NAMES: dict[float, str] = {
    # Stem 75-125 m north-west of and 40-120 m below the Northeast Ridge crest (bearing 41-45 deg) from
    # 1.1 km to 0.45 km out, 180-290 m off and 150-235 m below it farther out; on the crest only
    # within about 0.4 km of the summit. A flank, not the ridge.
    36.2: "north flank of the Northeast Ridge",
    # Stem through the South Col saddle (DEM 7858 m, 1.7 km at 158-159 deg; Camp 4) and up the crest
    # (within 0-75 m of it, 0-25 m below) past the South Summit to the summit.
    166.6: "Southeast Ridge from the South Col",
}
NAME_MATCH_DEG = 15.0
EDGE_LABEL = "fastest within this map only (edge-limited)"
APPROACH_NEAR_M = 2000.0           # results.md only: the side a route passes on, from its points this near


# ------------------------------------------------------------- helpers ----

def peak_memory_gb():
    """Peak working set of this process so far, in GB (1e9 bytes); None off Windows or on error."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32")          # private instances: the shared windll's prototypes stay untouched
    psapi = ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wintypes.HANDLE      # else the 64-bit pseudo-handle truncates to int
    k32.GetCurrentProcess.argtypes = []
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                                           wintypes.DWORD]
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return None
    return pmc.PeakWorkingSetSize / 1e9


def _rel(path):
    """path relative to the project root when it is inside it (for messages)."""
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def _site_rc(dem: DEM, site):
    """(row, col) of the pixel holding the site on dem's grid, or None if it is off the grid."""
    x, y = to_utm(site.lon, site.lat)
    if not (np.isfinite(x[0]) and np.isfinite(y[0])):
        return None
    r, c = dem.rowcol(float(x[0]), float(y[0]))
    h, w = dem.z.shape
    return (r, c) if 0 <= r < h and 0 <= c < w else None


def _square_res(dem: DEM) -> float:
    xres, yres = dem.res
    if xres != yres:
        raise ValueError(f"square pixels required, got {xres} x {yres} m")
    return float(xres)


def route_length_km(rows, cols, res_m) -> float:
    """Horizontal length of the polyline through the pixel centres (km)."""
    return float(np.hypot(np.diff(rows), np.diff(cols)).sum() * res_m / 1000.0)


def _bearing_gap_deg(a, b) -> float:
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def corridor_names(bearings_deg) -> dict[int, str]:
    """{corridor id: name} from CORRIDOR_NAMES: each name goes to the corridor whose bearing is
    nearest to the name's, if within NAME_MATCH_DEG; a corridor two names reach keeps the nearer."""
    best = {}                                            # id -> (gap, name)
    unmatched = []
    for key, name in CORRIDOR_NAMES.items():
        gaps = [_bearing_gap_deg(key, b) for b in bearings_deg]
        i = int(np.argmin(gaps)) if gaps else None
        if i is None or gaps[i] > NAME_MATCH_DEG:
            unmatched.append(f"{name!r} ({key:g} deg): no corridor within {NAME_MATCH_DEG:g} deg")
            continue
        if i in best:
            loser = (key, name) if gaps[i] >= best[i][0] else best[i][1:]
            unmatched.append(f"{loser[1]!r} ({loser[0]:g} deg): corridor {i} keeps a nearer name")
            if gaps[i] >= best[i][0]:
                continue
        best[i] = (gaps[i], key, name)
    for u in unmatched:
        print(f"warning: corridor name {u}", flush=True)
    return {i: name for i, (_, _, name) in sorted(best.items())}


def corridor_name(label, names=None) -> str:
    """"direct", "summit area", "corridor 3", or "<name> (corridor 3)" if names (id -> name) has one."""
    label = int(label)
    if label == DIRECT:
        return "direct"
    if label == SUMMIT_AREA:
        return "summit area"
    if names and label in names:
        return f"{names[label]} (corridor {label})"
    return f"corridor {label}"


def approach(rows, cols, z, summit, res_m, radius_m, near_m=APPROACH_NEAR_M) -> dict:
    """Where a route runs relative to the summit pixel, for results.md (offsets in km; north and
    east positive). start: the first pixel's offsets and height. north_km / south_km: the route's
    northernmost and southernmost rows relative to the summit row. near_dy_km: (min, max) north
    offset of its pixels outside the circle and within near_m of the summit (radius_m to near_m),
    None if it has none. entry: offsets, height and bearing (deg) of its last sampled vertex (pixel
    centre) outside the circle, the last one before it enters it for the last time; the segment
    from it crosses the circle a little further on. None if it starts inside."""
    rows, cols = np.asarray(rows), np.asarray(cols)
    tr, tc = summit
    km = res_m / 1000.0
    dy, dx = (tr - rows) * km, (cols - tc) * km
    d_m = np.hypot(dy, dx) * 1000.0
    out = dict(start_dx_km=float(dx[0]), start_dy_km=float(dy[0]), start_m=float(z[rows[0], cols[0]]),
               north_km=float(dy.max()), south_km=float(-dy.min()), near_dy_km=None, entry=None,
               radius_m=float(radius_m))
    outside = np.flatnonzero(d_m > radius_m)
    if outside.size:
        k = int(outside[-1])
        out["entry"] = dict(dx_km=float(dx[k]), dy_km=float(dy[k]), m=float(z[rows[k], cols[k]]),
                            bearing_deg=float(math.degrees(math.atan2(dx[k], dy[k])) % 360.0))
        near = (d_m > radius_m) & (d_m <= near_m)
        near[k + 1:] = False                       # before its last entry only
        if near.any():
            out["near_dy_km"] = (float(dy[near].min()), float(dy[near].max()))
    return out


def _ns(v):
    return "on the summit row" if v == 0 else f"{abs(v):.2f} km {'north' if v > 0 else 'south'}"


def _ew(v):
    return "" if v == 0 else f"{abs(v):.2f} km {'east' if v > 0 else 'west'}"


def _offset(dx, dy):
    parts = [p for p in (_ew(dx), "" if dy == 0 else _ns(dy)) if p]
    return " and ".join(parts) + " of the summit" if parts else "at the summit"


def _dist(m):
    return f"{m / 1000:g} km" if m >= 1000 else f"{m:.0f} m"


def approach_sentence(a, near_m=APPROACH_NEAR_M) -> str:
    """One sentence from approach(): where the route starts, passes and enters the circle."""
    n, so = a["north_km"], a["south_km"]
    t = (f"starts {_offset(a['start_dx_km'], a['start_dy_km'])} at {a['start_m']:.0f} m; its "
         f"northernmost row is {abs(n):.2f} km {'north' if n >= 0 else 'south'} of the summit row and its "
         f"southernmost {abs(so):.2f} km {'south' if so >= 0 else 'north'}")
    if a["near_dy_km"] is not None:
        lo, hi = a["near_dy_km"]
        side = (f"{min(lo, hi):.2f}-{max(lo, hi):.2f} km north" if lo > 0 else
                f"{-hi:.2f}-{-lo:.2f} km south" if hi < 0 else f"between {_ns(lo)} and {_ns(hi)}")
        t += (f"; from {_dist(a['radius_m'])} to {_dist(near_m)} from the summit (outside the circle) "
              f"it passes {side} of it")
    if a["entry"] is None:
        return t + "; it starts inside the circle."
    e = a["entry"]
    return (t + f"; its last sampled vertex outside the circle, before its last entry into the circle, "
                f"is at {e['m']:.0f} m and bearing {e['bearing_deg']:.0f} deg "
                f"({_offset(e['dx_km'], e['dy_km'])}).")


def site_heights_detail(rows, tol_m):
    """(ok, detail) of the sites' height check (real_route.validate_waypoints rows): a row that is
    not ok fails; a "qualified" one (raw check failed, sharp-summit allowance passed) is reported.
    The detail counts raw passes, qualified passes and failures separately."""
    if not rows:
        return True, "no site has a published altitude"
    bad = [r for r in rows if not r.ok]
    qual = [r for r in rows if r.ok and not r.raw_ok]
    raw = [r for r in rows if r.raw_ok]
    detail = (f"{len(rows)} sites with a published altitude: {len(raw)} raw "
              f"pass{'es' if len(raw) != 1 else ''} (DEM within {tol_m:.0f} m of the published altitude), "
              f"{len(qual)} qualified, {len(bad)} failed")
    if qual:
        detail += "; qualified: " + ", ".join(
            f"{r.name} (DEM {r.dem_m:.0f} m vs published {r.published_m:.0f} m, raw difference "
            f"{r.dem_m - r.published_m:+.0f} m; within {tol_m:.0f} m only after the {r.allowance_m:.0f} m "
            f"sharp-summit allowance)" for r in qual)
    if bad:
        detail += "; FAILED: " + ", ".join(
            f"{r.name} (DEM {_f(r.dem_m, '.0f')} m vs published {r.published_m:.0f} m, allowance "
            f"{r.allowance_m:.0f} m)" for r in bad)
    return not bad, detail


def thin_margin_line(agreement, minimum=TIME_SHARE_MIN):
    """results.md line on a 48 vs 64 time share less than 1 pp above its minimum, else None."""
    ts, n = agreement["time_share"], agreement["n_compared"]
    if not (isinstance(ts, float) and math.isfinite(ts)) or ts - minimum >= 0.01:
        return None
    margin_px = agreement["n_time_ok"] - math.ceil(minimum * n)
    if ts >= minimum:
        where = (f"{(ts - minimum) * 100:.4f} pp above its {minimum:.0%} minimum: {margin_px} pixels of {n} "
                 f"(the check fails once {margin_px + 1} more fall outside 1%)")
    else:
        where = f"{(minimum - ts) * 100:.4f} pp below its {minimum:.0%} minimum: {-margin_px} pixels of {n} short"
    return f"- **Thin margin:** the 48 vs 64 time share is {where}; worst relative gap {agreement['worst_rel']:.3%}"


def _timed(msg, t0):
    print(f"  {msg} ({time.perf_counter() - t0:.1f} s)", flush=True)


# ---------------------------------------------------------------- checks ----

def _check(checks, failures, label, ok, detail, failure=None):
    checks.append((label, bool(ok), detail))
    if not ok:
        failures.append(failure or f"{label}: {detail}")


def _phase3_window(wide, base, off, sites_by_name, phase3_hours, checks, failures):
    """Step 2. Returns the phase3 dict (times NaN where they could not be computed)."""
    p3 = dict(phase3_hours=float(phase3_hours), start_base=None, start_wide=None, summit_base=None,
              window_wide=None, window_h=math.nan, window_km=math.nan, full_h=math.nan,
              full_km=math.nan, finding=False, full_leaves_window=None)
    site = sites_by_name.get(NEPAL_BC)
    if site is None:
        _check(checks, failures, "Phase 3 window", False, f"no site named {NEPAL_BC!r}")
        return p3
    start = _site_rc(base, site)
    summit = tuple(int(v) for v in np.unravel_index(np.argmax(base.z), base.z.shape))
    p3["summit_base"] = summit
    if start is None:
        _check(checks, failures, "Phase 3 window", False,
               f"{NEPAL_BC} ({site.lat}, {site.lon}) is outside the base map")
        return p3
    p3["start_base"] = start
    if off is None:
        _check(checks, failures, "Phase 3 window", False, "the base grid cannot be placed on the wide grid")
        return p3
    r0, r1, c0, c1 = search_window(base.z.shape, start, summit, PHASE3_MARGIN_PX)
    dr, dc = off
    wr0, wr1, wc0, wc1 = r0 + dr, r1 + dr, c0 + dc, c1 + dc
    p3["window_wide"] = (wr0, wr1, wc0, wc1)
    start_w = (start[0] + dr, start[1] + dc)
    summit_w = (summit[0] + dr, summit[1] + dc)
    wide_summit = tuple(int(v) for v in np.unravel_index(np.argmax(wide.z), wide.z.shape))
    h, w = wide.z.shape
    problems = []
    if wide_summit != summit_w:
        problems.append(f"the wide summit pixel {wide_summit} is not the base summit {summit} "
                        f"shifted ({summit_w})")
    if wr0 < 0 or wc0 < 0 or wr1 > h or wc1 > w:
        problems.append(f"the window rows {wr0}:{wr1}, cols {wc0}:{wc1} fall off the wide grid "
                        f"({h} x {w})")
    if problems:
        _check(checks, failures, "Phase 3 window", False, "; ".join(problems),
               failure="Phase 3 window: " + "; ".join(problems))
        return p3
    p3["start_wide"] = start_w
    t0 = time.perf_counter()
    wf = time_to_target(wide.z[wr0:wr1, wc0:wc1], _square_res(wide), (summit_w[0] - wr0, summit_w[1] - wc0),
                        N_DIRS)
    s_win = (start_w[0] - wr0, start_w[1] - wc0)
    p3["window_h"] = float(wf.hours[s_win])
    if np.isfinite(wf.hours[s_win]):
        rows, cols = route_rc(wf, s_win)
        p3["window_km"] = route_length_km(rows, cols, wf.res_m)
    del wf
    _timed(f"Phase 3 window {wr1 - wr0} x {wc1 - wc0} px: {p3['window_h']:.6f} h", t0)
    diff = abs(p3["window_h"] - phase3_hours)
    _check(checks, failures, "Phase 3 window", diff <= PHASE3_TOL_H,
           f"{p3['window_h']:.6f} h from base pixel {start} in Phase 3's window (wide rows "
           f"{wr0}:{wr1}, cols {wc0}:{wc1}) vs Phase 3's {phase3_hours:.6f} h, |diff| {diff:.2e} h "
           f"(limit {PHASE3_TOL_H:g} h)")
    return p3


def _phase3_full(p3, field64, checks, failures):
    """Step 3's part of the Phase 3 comparison: the whole-map time and route from the same pixel,
    against the measured window time (not the rounded Phase 3 reference).

    The whole map contains the window, so its time can only be lower. Whole map more than
    PHASE3_TOL_H slower than the window, unreachable where the window is not, or more than
    PHASE3_TOL_H faster by a route that stays inside the window: an invariant fails. More than
    PHASE3_TOL_H faster by a route that leaves the window: a finding (a saving the larger map
    gives). Skipped when the window time is not finite (the window check has failed)."""
    s = p3["start_wide"]
    if s is None:
        return
    p3["full_h"] = float(field64.hours[s])
    if np.isfinite(field64.hours[s]):
        rows, cols = route_rc(field64, s)
        p3["full_km"] = route_length_km(rows, cols, field64.res_m)
        wr0, wr1, wc0, wc1 = p3["window_wide"]
        p3["full_leaves_window"] = bool(((rows < wr0) | (rows >= wr1) | (cols < wc0) | (cols >= wc1)).any())
    wh, fh = p3["window_h"], p3["full_h"]
    if not math.isfinite(wh):
        return
    d = fh - wh if math.isfinite(fh) else math.inf
    leaves = bool(p3["full_leaves_window"])
    if d > PHASE3_TOL_H:
        ok, why = False, "slower than the window, which the whole map contains"
    elif d < -PHASE3_TOL_H and not leaves:
        ok, why = False, "faster by a route that stays inside the window, which the window search would have found"
    else:
        ok, why = True, ("faster by a route that leaves the window: a finding" if d < -PHASE3_TOL_H else
                         f"equal within {PHASE3_TOL_H:g} h")
    p3["finding"] = bool(ok and d < -PHASE3_TOL_H)
    _check(checks, failures, "Phase 3 whole map vs window", ok,
           f"whole map {fh:.6f} h vs window {wh:.6f} h from the same pixel, difference {d:+.2e} h: {why}")


# ------------------------------------------------------------------- run ----

def _expansion(wide, field64, summit, edge_mask, expanded, checks, failures) -> dict:
    """Step 5's expansion test. expanded: (DEM, names of its failed build checks), or None.
    Returns the measurements; ex["changed"] is the bool mask of changed pixels (None if the test
    could not run, which is a failure)."""
    ex = dict(box=EXPAND_BOX, shape=None, offset=None, overlap_m=math.nan, changed=None, n_changed=0,
              n_added=0, added_max_edge_m=math.nan, max_saving=math.nan, worst_rc=None)
    if expanded is None:
        _check(checks, failures, "expansion test", False, "no expanded map was given")
        return ex
    edem, efailed = expanded
    try:
        emb, off, ex["overlap_m"] = embed_wide(edem, wide)
    except ValueError as e:
        _check(checks, failures, "expansion test", False, f"the expanded map cannot hold the wide map: {e}")
        return ex
    _check(checks, failures, "expanded DEM build", not efailed,
           "no failed checks" if not efailed else "failed: " + ", ".join(efailed))
    if efailed:
        return ex
    ex["shape"], ex["offset"] = emb.z.shape, off
    t0 = time.perf_counter()
    ef = time_to_target(emb.z, _square_res(wide), (summit[0] + off[0], summit[1] + off[1]), N_DIRS)
    del emb
    changed = expansion_changed(field64, ef, off)
    h, w = field64.hours.shape
    full, exp_h = field64.hours, ef.hours[off[0]:off[0] + h, off[1]:off[1] + w]
    with np.errstate(invalid="ignore", divide="ignore"):
        saving = np.where(np.isfinite(full) & (full > 0), (full - exp_h) / full, -np.inf)
    del ef
    added = changed & ~edge_mask
    dist = _edge_distance_m((h, w), field64.res_m)
    ex.update(changed=changed, n_changed=int(changed.sum()), n_added=int(added.sum()),
              added_max_edge_m=float(dist[added].max()) if added.any() else 0.0,
              max_saving=float(saving.max()), worst_rc=tuple(int(v) for v in np.unravel_index(
                  np.argmax(saving), saving.shape)))
    _timed(f"expanded map {ex['shape'][0]} x {ex['shape'][1]} px: {ex['n_changed']} pixels changed by > 1%, "
           f"{ex['n_added']} beyond the shrink test", t0)
    _check(checks, failures, "expansion test", True,
           f"{ex['n_changed']} pixels more than 1% faster on the expanded map, now edge-limited; "
           f"{ex['n_added']} of them beyond the shrink test (up to {ex['added_max_edge_m']:.0f} m from the edge)")
    return ex


def run(wide: DEM, base: DEM, wide_failed: list[str], sites: list, phase3_hours: float = PHASE3_C64_HOURS,
        write: bool = True, expanded=None) -> dict:
    """Compute, check and report the Phase 4 map; write the outputs only if every check passes.
    expanded: (DEM, names of its failed build checks) for the expansion test; without it the
    test, and so the run, fails."""
    t_run = time.perf_counter()
    failures, checks = [], []
    res = _square_res(wide)
    h, w = wide.z.shape
    sites_by_name = {s.name: s for s in sites}
    print(f"wide map {h} x {w} px at {res:g} m; base map {base.z.shape[0]} x {base.z.shape[1]} px", flush=True)

    # 1. the wide map's build checks and its overlap with the base map
    _check(checks, failures, "wide DEM build", not wide_failed,
           "no failed checks" if not wide_failed else "failed: " + ", ".join(wide_failed))
    try:
        off = base_offset_rc(wide, base)
        overlap = overlap_max_diff_m(wide, base)
        detail = (f"max |wide - base| {overlap:.4f} m on the shared pixels (limit {OVERLAP_TOL_M} m); "
                  f"base pixel (0, 0) is wide pixel {off}")
    except ValueError as e:
        off, overlap, detail = None, math.nan, f"the grids cannot be compared: {e}"
    _check(checks, failures, "overlap", overlap <= OVERLAP_TOL_M, detail)

    site_rc = {s.name: _site_rc(wide, s) for s in sites}
    off_map = [s for s in sites if site_rc[s.name] is None]
    _check(checks, failures, "sites on the wide map", not off_map,
           f"all {len(sites)} inside" if not off_map else
           "outside: " + ", ".join(f"{s.name} ({s.lat}, {s.lon})" for s in off_map))

    heights = validate_waypoints(wide, [s for s in sites if s.published_alt_m is not None],
                                 tol_m=phase3_route.WAYPOINT_TOL_M)
    ok, detail = site_heights_detail(heights, phase3_route.WAYPOINT_TOL_M)
    _check(checks, failures, f"sites' DEM heights within {phase3_route.WAYPOINT_TOL_M:.0f} m", ok, detail)

    # 2. Phase 3's window
    print("Phase 3 window:", flush=True)
    phase3 = _phase3_window(wide, base, off, sites_by_name, phase3_hours, checks, failures)

    # 3. the 64-heading field and what is derived from it
    summit = tuple(int(v) for v in np.unravel_index(np.argmax(wide.z), wide.z.shape))
    print(f"64-heading field to the summit pixel {summit} ({wide.z[summit]:.0f} m):", flush=True)
    t0 = time.perf_counter()
    field64 = time_to_target(wide.z, res, summit, N_DIRS)
    _timed("field", t0)
    _phase3_full(phase3, field64, checks, failures)
    t0 = time.perf_counter()
    corridors = find_corridors(field64, CORRIDOR_RADIUS_M, TRUNK_FRAC, LINK_M)
    upstream = upstream_area(field64)
    _timed(f"{len(corridors.bearings_deg)} corridors, upstream area", t0)
    t0 = time.perf_counter()
    steep = steep_share_field(wide, field64)
    _timed("steep share", t0)
    reachable = float(np.isfinite(field64.hours).mean())
    _check(checks, failures, "reachable", reachable > 0, f"{reachable:.4%} of the pixels reach the summit")

    # 4. the 48-heading field
    print("48-heading field:", flush=True)
    t0 = time.perf_counter()
    field48 = time_to_target(wide.z, res, summit, CHECK_DIRS)
    c48 = find_corridors(field48, CORRIDOR_RADIUS_M, TRUNK_FRAC, LINK_M)
    _timed(f"field and {len(c48.bearings_deg)} corridors", t0)
    c48_bearings = list(c48.bearings_deg)

    # 5. the shrunk rerun: edge reach D and the edge-limited mask
    b = int(SHRINK_PX)
    print(f"shrunk field ({b} px border):", flush=True)
    t0 = time.perf_counter()
    if b <= summit[0] < h - b and b <= summit[1] < w - b:
        shrunk = time_to_target(wide.z[b:h - b, b:w - b], res, (summit[0] - b, summit[1] - b), N_DIRS)
        reach_m = shrink_reach_m(field64, shrunk, b)
        del shrunk
        _timed(f"D = {reach_m:.0f} m", t0)
        edge_mask = edge_limited(field64, reach_m)
        print("expanded field:", flush=True)
        expansion = _expansion(wide, field64, summit, edge_mask, expanded, checks, failures)
        if expansion["changed"] is not None:
            edge_mask = edge_mask | expansion["changed"]
        for name in BASE_CAMPS:
            rc = site_rc.get(name)
            if name not in sites_by_name:
                _check(checks, failures, f"{name} not edge-limited", False, "no such site")
            elif rc is not None:
                edge_m = min(rc[0], rc[1], h - 1 - rc[0], w - 1 - rc[1]) * res
                moved = expansion["changed"] is not None and bool(expansion["changed"][rc])
                _check(checks, failures, f"{name} not edge-limited", not edge_mask[rc],
                       f"pixel {rc} is {edge_m:.0f} m from the map edge (D = {reach_m:.0f} m); "
                       f"faster on the expanded map: {'yes' if moved else 'no'}; "
                       f"edge-limited: {'yes' if edge_mask[rc] else 'no'}",
                       failure=f"{name} pixel {rc} is edge-limited ({edge_m:.0f} m from the edge, "
                               f"D = {reach_m:.0f} m)")
    else:
        reach_m = math.nan
        expansion = _expansion(wide, field64, summit, np.ones((h, w), dtype=bool), None, [], [])
        edge_mask = np.ones((h, w), dtype=bool)
        _check(checks, failures, "edge reach", False,
               f"the summit {summit} is not inside the map shrunk by {b} px")

    # 6. 48 vs 64 headings outside the edge mask (fail closed: NaN shares fail)
    agreement = heading_agreement(field64, field48, corridors, c48, edge_mask)
    del field48, c48
    ts, cs = agreement["time_share"], agreement["corridor_share"]
    _check(checks, failures, "48 vs 64 times", ts >= TIME_SHARE_MIN,
           f"{ts:.4%} of {agreement['n_compared']} pixels within 1% (need >= {TIME_SHARE_MIN:.0%}); "
           f"worst {agreement['worst_rel']:.3%}")
    _check(checks, failures, "48 vs 64 corridors", cs >= CORRIDOR_SHARE_MIN,
           f"{cs:.4%} of {agreement['n_compared']} pixels in the same corridor "
           f"(need >= {CORRIDOR_SHARE_MIN:.0%})")

    # 7. the independent judge
    print(f"judge ({JUDGE_N} pixels + {len(sites) - len(off_map)} sites):", flush=True)
    t0 = time.perf_counter()
    extra = [site_rc[s.name] for s in sites if site_rc[s.name] is not None]
    judged = judge_sample(wide, field64, steep, n=JUDGE_N, seed=JUDGE_SEED, extra_rc=extra)
    _timed("judged", t0)
    bad = [r for r in judged if not r.ok]
    _check(checks, failures, "judge", bool(judged) and not bad,
           f"{len(judged) - len(bad)} of {len(judged)} routes agree (time within max(2%, 0.01 h), "
           f"steep share within 1 pp)" + ("" if not bad else "; e.g. " + "; ".join(
               f"{r.rc}: {r.detail}" for r in bad[:3])))

    site_rows = []
    for s in sites:
        rc = site_rc[s.name]
        row = dict(name=s.name, lat=s.lat, lon=s.lon, rc=rc, hours=math.nan, corridor=None,
                   length_km=math.nan, steep_share=math.nan, edge_limited=None, approach=None)
        if rc is not None:
            row.update(hours=float(field64.hours[rc]), corridor=int(corridors.label[rc]),
                       steep_share=float(steep[rc]), edge_limited=bool(edge_mask[rc]))
            if np.isfinite(field64.hours[rc]):
                rows, cols = route_rc(field64, rc)
                row["length_km"] = route_length_km(rows, cols, res)
                row["approach"] = approach(rows, cols, wide.z, summit, res, corridors.radius_m)
        site_rows.append(row)

    out = dict(failures=failures, checks=checks, field64=field64,
               field48=None,                 # freed after the agreement check (memory); see agreement
               corridors=corridors, corridors48_bearings_deg=c48_bearings, upstream=upstream,
               edge_mask=edge_mask, steep=steep, reach_m=reach_m, agreement=agreement, judge=judged,
               expansion={k: v for k, v in expansion.items() if k != "changed"},
               site_heights=heights, phase3=phase3, sites=site_rows, summit=summit, overlap_m=overlap, wide_failed=list(wide_failed),
               edge_share=float(edge_mask.mean()), corridor_names=corridor_names(corridors.bearings_deg))
    out["peak_gb"] = peak_memory_gb()             # re-sampled by write_outputs once the figures are staged
    out["peak_when"] = "at the end of the checks, before anything is written"
    out["runtime_s"] = time.perf_counter() - t_run
    out["lines"] = report_lines(out)
    print("\n" + "\n".join(out["lines"]), flush=True)

    if failures:
        print(f"{len(failures)} check(s) failed; maps, results and figures NOT written.")
    elif write:
        print("all checks passed\n")
        write_outputs(wide, out)
    return out


# ---------------------------------------------------------------- report ----

def _f(v, fmt):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, fmt)


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return out + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]


def judge_gaps(rows):
    """(median, p99, max) of |search - judged| / judged over the judged routes with finite times."""
    g = np.array([abs(r.search_h - r.judged_h) / r.judged_h for r in rows
                  if np.isfinite(r.search_h) and np.isfinite(r.judged_h) and r.judged_h > 0])
    if g.size == 0:
        return math.nan, math.nan, math.nan
    return float(np.median(g)), float(np.percentile(g, 99)), float(g.max())


def final_approach_lines(out) -> list[str]:
    """### Final approach: what a corridor does and does not say, and each base camp's route."""
    names, c = out["corridor_names"], out["corridors"]
    L = ["### Final approach", "",
         f"A corridor describes only the route's final approach: where it last enters the "
         f"{c.radius_m:.0f} m circle around the summit. It says nothing about the valley the route starts "
         f"in or the side of the mountain it climbs before that.", ""]
    for s in out["sites"]:
        if s["name"] not in BASE_CAMPS:
            continue
        if s["corridor"] is None or s.get("approach") is None:
            L.append(f"- {s['name']}: no route (off the map or unreachable).")
            continue
        L.append(f"- {s['name']}: {corridor_name(s['corridor'], names)}, route {s['length_km']:.2f} km. "
                 f"It {approach_sentence(s['approach'])}")
    return L


def expansion_lines(out) -> list[str]:
    ex = out.get("expansion")
    if not ex or ex.get("shape") is None:
        return ["- expansion test: not run"]
    b = ex["box"]
    r, c = ex["offset"]
    return [f"- expansion test: the map enlarged to {b['south']:.2f}-{b['north']:.2f} N, "
            f"{b['west']:.2f}-{b['east']:.2f} E ({ex['shape'][0]} x {ex['shape'][1]} px; the wide grid at its "
            f"row {r}, column {c}), the wide heights kept on every shared pixel (they differed there by at "
            f"most {ex['overlap_m']:.4f} m before), rerun with 64 headings to the same summit: "
            f"{ex['n_changed']} pixels more than 1% faster (largest saving {ex['max_saving']:.2%}, at "
            f"{ex['worst_rc']}); {ex['n_added']} of them were not edge-limited by the shrink test, up to "
            f"{ex['added_max_edge_m']:.0f} m in from the edge. All of them are now edge-limited. A larger "
            f"map still could change more pixels."]


def memory_line(out) -> str:
    gb = out["peak_gb"]
    return (f"- peak memory: {gb:.2f} GB against the {MEMORY_TARGET_GB:g} GB target"
            + (" **(OVER TARGET)**" if gb > MEMORY_TARGET_GB else "")
            + (f" (peak working set of the whole process, sampled {out['peak_when']})"
               if out.get("peak_when") else ""))


def report_lines(out) -> list[str]:
    p3, c, ag = out["phase3"], out["corridors"], out["agreement"]
    names = out["corridor_names"]
    L = ["# Phase 4: hours to the summit from every pixel of the wide map", ""]
    if p3["finding"]:
        L += [f"**Finding:** from Phase 3's start pixel (base {p3['start_base']}), the whole-map route takes "
              f"{p3['full_h']:.6f} h ({p3['full_km']:.2f} km), {p3['window_h'] - p3['full_h']:.6f} h less "
              f"than the route inside Phase 3's search window, {p3['window_h']:.6f} h ({p3['window_km']:.2f} km; "
              f"Phase 3: {p3['phase3_hours']:.6f} h). The whole-map route leaves that window.", ""]
    L += [f"- {'PASS' if ok else 'FAIL'} {label}: {detail}" for label, ok, detail in out["checks"]]
    L += [f"- Phase 3 start, whole map: {_f(p3['full_h'], '.6f')} h ({_f(p3['full_km'], '.2f')} km); "
          f"window route {_f(p3['window_km'], '.2f')} km; finding: {'yes' if p3['finding'] else 'no'}", ""]

    lab = c.label
    hours = out["field64"].hours
    usable = np.isfinite(hours) & ~np.asarray(out["edge_mask"], dtype=bool)
    rows = []
    for i, (bearing, flow) in enumerate(zip(c.bearings_deg, c.flow)):
        sel = lab == i
        hh = hours[sel & usable]
        rows.append([i, names.get(i, corridor_name(i)), f"{bearing:.1f}", flow, f"{sel.mean():.2%}",
                     _f(float(np.median(hh)) if hh.size else math.nan, ".2f")])
    for k in (DIRECT, SUMMIT_AREA):
        sel = lab == k
        hh = hours[sel & usable]
        rows.append([k, corridor_name(k), "", "", f"{sel.mean():.2%}",
                     _f(float(np.median(hh)) if hh.size else math.nan, ".2f")])
    L += ["## Corridors", "",
          f"Each pixel is labelled by where its route last enters the {c.radius_m:.0f} m circle around "
          f"the summit. " + (
              "Names are the terrain feature each corridor's trunk climbs, judged from "
              "figures/phase4_arrival_sides.png and the DEM; they are labels only." if names else
              "No corridor is named; they are numbered.") + " Median hours leave out the edge-limited "
          "pixels.", ""]
    L += _table(["id", "name", "bearing (deg)", "flow (px)", "area share",
                 "median hours (not edge-limited)"], rows) + [""]
    L += final_approach_lines(out) + [""]

    L += ["## Named sites", ""]
    L += _table(["site", "lat", "lon", "pixel", "hours", "corridor", "length (km)", "steep share",
                 "edge-limited"],
                [[s["name"], f"{s['lat']:.5f}", f"{s['lon']:.5f}", s["rc"] if s["rc"] else "off map",
                  _f(s["hours"], ".2f"),
                  corridor_name(s["corridor"], names) if s["corridor"] is not None else "n/a",
                  _f(s["length_km"], ".2f"), _f(s["steep_share"], ".1%"),
                  "n/a" if s["edge_limited"] is None else ("yes" if s["edge_limited"] else "no")]
                 for s in out["sites"]]) + [""]

    med, p99, mx = judge_gaps(out["judge"])
    steep_gap = max((abs(r.steep_field - r.steep_judge) for r in out["judge"]
                     if np.isfinite(r.steep_field) and np.isfinite(r.steep_judge)), default=math.nan)
    L += ["## Measurements", "",
          f"- D, the reach observed in the shrink test (a rerun on the map shrunk by {SHRINK_PX} px; the "
          f"largest distance in from the shrunk edge at which a time moved by more than 1%): "
          f"{_f(out['reach_m'], '.0f')} m. It is not a bound on how far the edge can matter: see the "
          f"expansion test.",
          *expansion_lines(out),
          f"- edge-limited share: {out['edge_share']:.2%} of the pixels (route touches the outermost ring, "
          f"within D of the edge, or more than 1% faster on the expanded map)",
          f"- 48 vs 64 headings over {ag['n_compared']} pixels not edge-limited: times within 1% at "
          f"{_f(ag['time_share'], '.4%')} (worst {_f(ag['worst_rel'], '.3%')}); same corridor at "
          f"{_f(ag['corridor_share'], '.4%')}; 48-heading corridors at "
          f"{', '.join(f'{v:.1f}' for v in out['corridors48_bearings_deg']) or 'none'} deg, matched "
          f"{ {k: v for k, v in ag['matching'].items() if k >= 0} } (48 id: 64 id; one to one, closest "
          f"first, within {ag['match_max_deg']:.2f} deg = {MATCH_ARC_M:.0f} m of arc on the circle); "
          f"unmatched 48: {ag['unmatched48'] or 'none'}; unmatched 64: {ag['unmatched64'] or 'none'}; "
          f"split (several 48 corridors in range of one 64): {ag['split'] or 'none'}",
          *([thin] if (thin := thin_margin_line(ag)) else []),
          f"- judge, {len(out['judge'])} routes: |search - judged| / judged median {_f(med, '.4%')}, "
          f"p99 {_f(p99, '.4%')}, max {_f(mx, '.4%')}; steep share gap max "
          f"{_f(steep_gap * 100 if math.isfinite(steep_gap) else math.nan, '.3f')} pp",
          "",
          "## Fixed corridor parameters", "",
          f"- trunk flow threshold: {TRUNK_FRAC:.0%} of the map's pixels ({c.trunk_min} px)",
          f"- circle radius: {CORRIDOR_RADIUS_M:.0f} m",
          f"- single-linkage distance along the circle: {LINK_M:.0f} m",
          "",
          "## Run", ""]
    gb = out["peak_gb"]
    if gb is None:
        L.append(f"- peak memory: not measured on this platform (target {MEMORY_TARGET_GB:g} GB)")
    else:
        L.append(memory_line(out))
    L += [f"- run() time, excluding pre-run tests and DEM build: {out['runtime_s']:.0f} s", "",
          "These are modelled walking hours on terrain alone (Tobler's hiking function on the DEM): "
          "no weather, altitude, acclimatisation, rests, fixed ropes, crevasses or permits."]
    if out["failures"]:
        L += ["", "## FAILED CHECKS", ""] + [f"- {f}" for f in out["failures"]]
    return L


# --------------------------------------------------------------- writing ----

def owned_outputs():
    """{published path: path relative to a generation directory} for every file this pipeline owns."""
    paths = {WIDE_DEM_PATH: f"data/{WIDE_DEM_PATH.name}"}
    paths |= {OUT_DIR / n: f"phase4/{n}" for n in ("hours.tif", "corridor.tif", "edge_limited.tif",
                                                   "steep_share.tif", "next.npy", "results.csv",
                                                   "results.md")}
    paths |= {FIG_DIR / n: f"figures/{n}" for n in FIGURES}
    return paths


def recover_pending_backup():
    publishing.recover_pending_backup(PREVIOUS_DIR, owned_outputs(), _rel)


def publish(staged):
    publishing.publish(staged, owned_outputs(), PREVIOUS_DIR, _rel)


_TAGS = {
    "hours.tif": "fastest modelled walking time to the summit pixel (h); inf = cannot reach it",
    "corridor.tif": "approach corridor id >= 0; -1 direct; -2 within 500 m of the summit",
    "edge_limited.tif": "1 = edge-limited: the route touches the map edge, the pixel is within D of it, "
                        "or its time is more than 1% lower on the expanded map",
    "steep_share.tif": "share of the route's horizontal length on terrain steeper than 45 deg; NaN = unreachable",
}


def write_geotiff(path, data, dtype, dem: DEM, nodata=None, description=None, tags=None):
    """Write one band on dem's grid and check that it reads back identically (NaN equal to NaN).
    tags: extra dataset tags (str -> str)."""
    data = np.asarray(data).astype(dtype)
    h, w = data.shape
    if (h, w) != dem.z.shape:
        raise ValueError(f"{path.name}: shape {data.shape} is not the grid's {dem.z.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    floating = np.issubdtype(data.dtype, np.floating)
    profile = dict(driver="GTiff", width=w, height=h, count=1, dtype=dtype, crs=dem.crs,
                   transform=dem.transform, compress="deflate", predictor=3 if floating else 2, tiled=True)
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(data, 1)
        if description:
            ds.update_tags(description=description)
        if tags:
            ds.update_tags(**tags)
    with rasterio.open(path) as ds:
        back = ds.read(1)
        same = (ds.transform == dem.transform and ds.crs == dem.crs and back.dtype == data.dtype
                and np.array_equal(back, data, equal_nan=floating))
    if not same:
        raise RuntimeError(f"{path.name} does not read back identically")


def corridor_tags(bearings_deg, names) -> dict[str, str]:
    """corridor.tif's tags: corridor_<id>_bearing_deg for every corridor, corridor_<id>_name if named."""
    tags = {f"corridor_{i}_bearing_deg": f"{b:.1f}" for i, b in enumerate(bearings_deg)}
    tags |= {f"corridor_{i}_name": n for i, n in names.items()}
    return tags


def _tagged_names(tags) -> dict[int, str]:
    """{id: name} from corridor.tif's tags (corridor_tags)."""
    return {int(k.split("_")[1]): v for k, v in tags.items()
            if k.startswith("corridor_") and k.endswith("_name") and k.split("_")[1].isdigit()}


def write_results_csv(out, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["name", "lat", "lon", "row", "col", "hours", "corridor", "length_km", "steep_share",
                     "edge_limited"])
        for s in out["sites"]:
            rc = s["rc"]
            wr.writerow([s["name"], f"{s['lat']:.7f}", f"{s['lon']:.7f}",
                         "" if rc is None else rc[0], "" if rc is None else rc[1],
                         "" if rc is None else f"{s['hours']:.6f}",
                         "" if s["corridor"] is None else s["corridor"],
                         "" if math.isnan(s["length_km"]) else f"{s['length_km']:.3f}",
                         "" if math.isnan(s["steep_share"]) else f"{s['steep_share']:.4f}",
                         "" if s["edge_limited"] is None else int(s["edge_limited"])])
    print(f"wrote {_rel(path)}")


def write_outputs(wide, out):
    """Write the whole run to STAGE_DIR, sample peak memory once the figures are drawn and write
    results.md with it (out["lines"] is updated), check the run is complete, then publish it.
    A failure while staging leaves the published outputs untouched and says so; publish reports
    its own outcome (a failure before its commit point is rolled back; after it the run is live)."""
    shutil.rmtree(STAGE_DIR, ignore_errors=True)
    data_dir, p4, figs = STAGE_DIR / "data", STAGE_DIR / "phase4", STAGE_DIR / "figures"
    for d in (data_dir, p4, figs):
        d.mkdir(parents=True)
    staged = {}
    try:
        try:
            _stage(wide, out, data_dir, p4, figs, staged)
        except BaseException:
            publishing.safe_print("writing failed: nothing published; the previous outputs are unchanged")
            raise
        publish(staged)
    finally:
        shutil.rmtree(STAGE_DIR, ignore_errors=True)


def _stage(wide, out, data_dir, p4, figs, staged):
    """write_outputs' staging: every output into STAGE_DIR, results.md last (after the figures and
    the memory sample), then the completeness checks. Fills staged {published path: staged file}."""
    write_dem(wide, data_dir / WIDE_DEM_PATH.name, WIDE_BOX)
    staged[WIDE_DEM_PATH] = data_dir / WIDE_DEM_PATH.name
    f = out["field64"]
    tags = {"hours.tif": None, "edge_limited.tif": None, "steep_share.tif": None,
            "corridor.tif": corridor_tags(out["corridors"].bearings_deg, out["corridor_names"])}
    for name, data, dtype, nodata in (("hours.tif", f.hours, "float64", None),
                                      ("corridor.tif", out["corridors"].label, "int16", None),
                                      ("edge_limited.tif", out["edge_mask"], "uint8", None),
                                      ("steep_share.tif", out["steep"], "float32", float("nan"))):
        write_geotiff(p4 / name, data, dtype, wide, nodata, _TAGS[name], tags[name])
        print(f"wrote {_rel(p4 / name)}")
    np.save(p4 / "next.npy", np.asarray(f.next_idx, dtype=np.int32))
    print(f"wrote {_rel(p4 / 'next.npy')}")
    write_results_csv(out, p4 / "results.csv")

    plot_hours_to_summit(wide, out, figs / FIGURES[0])
    plot_arrival_sides(wide, out, figs / FIGURES[1])
    for n in FIGURES:
        staged[FIG_DIR / n] = figs / n

    # the memory figure covers the whole run, rendering and export included
    out["peak_gb"] = peak_memory_gb()
    out["peak_when"] = "after every output and figure was staged, before publishing"
    out["lines"] = report_lines(out)
    if out["peak_gb"] is not None:
        print(memory_line(out), flush=True)
    (p4 / "results.md").write_text("\n".join(out["lines"]) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {_rel(p4 / 'results.md')}")
    for n in ("hours.tif", "corridor.tif", "edge_limited.tif", "steep_share.tif", "next.npy",
              "results.csv", "results.md"):
        staged[OUT_DIR / n] = p4 / n

    missing = [str(_rel(p)) for p in staged.values() if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"staged run is incomplete (missing or empty: {', '.join(missing)})")
    if set(staged) != set(owned_outputs()):
        raise RuntimeError("staged run does not match the owned outputs")


# ------------------------------------------------------------ route_from ----

def _published_field():
    """(wide DEM, TimeField) from the published files."""
    wide = load_dem(WIDE_DEM_PATH)
    nxt = np.load(OUT_DIR / "next.npy")
    with rasterio.open(OUT_DIR / "hours.tif") as ds:
        hours = ds.read(1)
    if hours.shape != wide.z.shape or nxt.shape != wide.z.shape:
        raise RuntimeError(f"published files disagree in shape: DEM {wide.z.shape}, hours {hours.shape}, "
                           f"next {nxt.shape}")
    target = np.flatnonzero(hours.ravel() == 0.0)
    if target.size != 1:
        raise RuntimeError(f"hours.tif has {target.size} pixels at 0 h, expected the summit alone")
    tr, tc = divmod(int(target[0]), wide.z.shape[1])
    return wide, TimeField(hours, nxt, (tr, tc), N_DIRS, _square_res(wide))


def _check_latlon(lat, lon):
    """ValueError unless -90 <= lat <= 90 and -180 <= lon <= 180 (finite)."""
    lat, lon = float(lat), float(lon)
    if not (math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(f"({lat}, {lon}) is not a latitude and longitude: need -90 <= lat <= 90 "
                         f"and -180 <= lon <= 180 (degrees)")


def _query_rc(wide, lat, lon):
    _check_latlon(lat, lon)
    x, y = to_utm(lon, lat)
    h, w = wide.z.shape
    if np.isfinite(x[0]) and np.isfinite(y[0]):
        r, c = wide.rowcol(float(x[0]), float(y[0]))
        if 0 <= r < h and 0 <= c < w:
            return r, c
    raise ValueError(f"the point ({lat}, {lon}) is outside the wide map ({_rel(WIDE_DEM_PATH)})")


def _route(wide, field, lat, lon):
    r, c = _query_rc(wide, lat, lon)
    if not np.isfinite(field.hours[r, c]):
        raise ValueError(f"the point ({lat}, {lon}), pixel {(r, c)}, cannot reach the summit")
    rows, cols = route_rc(field, (r, c))
    return Route(f"from ({lat:.5f}, {lon:.5f})", wide.x[cols], wide.y[rows], float(field.hours[r, c])), (r, c)


def route_from(lat: float, lon: float) -> Route:
    """The published fastest route from (lat, lon) to the summit, read from the published
    WIDE_DEM_PATH, OUT_DIR/next.npy and OUT_DIR/hours.tif. Its search_cost_h is hours.tif
    at the start pixel; at the summit pixel it is a single vertex with 0 h. Raises
    ValueError naming the point if it is off the map or cannot reach the summit."""
    _check_latlon(lat, lon)
    return _route(*_published_field(), lat, lon)[0]


def route_summary(lat: float, lon: float) -> str:
    """One line: the published route's time, length, corridor and steep share, and, if the pixel
    is set in edge_limited.tif, that the time is fastest within this map only."""
    _check_latlon(lat, lon)
    route, rc = _route(*_published_field(), lat, lon)
    with rasterio.open(OUT_DIR / "corridor.tif") as ds:
        corridor = int(ds.read(1)[rc])
        names = _tagged_names(ds.tags())
    with rasterio.open(OUT_DIR / "steep_share.tif") as ds:
        steep = float(ds.read(1)[rc])
    with rasterio.open(OUT_DIR / "edge_limited.tif") as ds:
        edge = bool(ds.read(1)[rc])
    length_km = float(np.hypot(np.diff(route.x), np.diff(route.y)).sum() / 1000.0)
    return (f"{route.name}, pixel {rc}: {route.search_cost_h:.2f} h to the summit, {length_km:.2f} km, "
            f"{corridor_name(corridor, names)}, steep share {steep:.1%}"
            f"{'; ' + EDGE_LABEL if edge else ''} "
            f"({len(route.x)} vertices; modelled walking hours on terrain alone)")


# ------------------------------------------------------------------ main ----

def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 4: hours to the summit from every pixel.")
    ap.add_argument("--from", dest="from_", nargs=2, type=float, metavar=("LAT", "LON"),
                    help="print the published route from this point and exit")
    args = ap.parse_args(argv)
    # A console without UTF-8 (Windows cp1252) must not crash the report after the search.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if args.from_ is not None:
        try:
            print(route_summary(*args.from_))
        except (ValueError, OSError, RuntimeError) as e:
            print(f"error: {e}")
            sys.exit(1)
        sys.exit(0)
    code = pytest.main(["-q", str(ROOT / "tests"), "-k", "not pipeline"])
    if code != 0:
        print(f"tests failed (pytest exit code {int(code)}); nothing computed or written.")
        sys.exit(1)
    print()
    recover_pending_backup()
    wide, failed = build_wide_dem()
    expanded = build_expanded_dem()
    out = run(wide, load_dem(), failed, named_sites(), expanded=expanded)
    sys.exit(1 if out["failures"] else 0)


if __name__ == "__main__":
    main()
