"""Phase 3: the fastest walking route from Everest Base Camp to the summit.

Steps:
  1. Endpoints: the pixel containing Base Camp and the highest DEM pixel.
  2. Convergence ladder: Dijkstra on 16, then 32 (48, 64 if needed) headings
     until two neighbouring sizes agree (judged times within the tie band,
     >= 90% of each route within 250 m of the other). The larger of the pair
     is the incumbent. The tie band comes from C16's search-vs-judge gap.
  3. Window check: the incumbent is rerun on a wider window and must agree.
  4. Baselines B (8 headings) and A (the PDF method) challenge the incumbent;
     a challenger wins only if it is faster by more than the tie band.
  5. The mapped South Col route (OpenStreetMap, traced from aggregated GPS
     activity) is validated against published altitudes, timed by the same
     judge, and compared with the winner. Its rows must match the frozen
     extraction (MAPPED_ROUTE_SHA256). If any search check failed (ladder,
     window, endpoints, window edge, search-vs-judge gap) there is no winner
     and no comparison, only the measurements.
  6. Only if every check passes: write data/routes/ and the three figures,
     staged first and published as one unit (the previous run is kept in
     .phase3_previous/; it is restored if publishing fails before the last
     new file is in place, and a backup left pending by an interrupted
     publish is recovered before the next one).

Every route is timed by route_judge.judge, which shares no code with the
search.

    python phase3_route.py
"""
import csv
import math
import os
import shutil
import sys
import time

import numpy as np
import pytest

import publishing
import route_baseline_pdf
from phase3_figures import dem_heights, plot_profile, plot_routes_3d, plot_routes_map
from real_route import (MAPPED_ROUTE_SHA256, MARKER_NOTES, ROUTE_NAME, SHARP_SUMMITS,
                        SUMMIT_DEFICIT_M, load_waypoints, real_route, reference_digest,
                        track_connectors, validate_waypoints)
from route_compare import (corridor_share, distance_to_polyline, endpoints_inside,
                           routes_agree, select_winner, separation, split_points, tie_band)
from publishing import RollbackFailed  # noqa: F401  (re-exported)
from route_judge import STEEP_TERRAIN_DEG, judge
from route_search import Route, fastest_route
from terrain import BASE_CAMP, FIG_DIR, ROOT, load_dem, to_lonlat, to_utm

ROUTES_DIR = ROOT / "data" / "routes"
LADDER = (16, 32, 48, 64)
MARGIN_M = 5000.0          # search window: the endpoints' bounding box grown by this
WIDE_MARGIN_M = 8000.0     # window check: the incumbent rerun on this wider window
MAX_SEARCH_GAP = 0.02      # C's search cost must match its judged time within 2%
WAYPOINT_TOL_M = 150.0
CHALLENGERS = ["B8", "A"]  # in order of challenge
REAL = ROUTE_NAME           # the mapped South Col route
FILE_STEMS = {REAL: "mapped_south_col"}
FIGURES = ("phase3_routes_map.png", "phase3_routes_3d.png", "phase3_profile.png")
# Every route CSV this pipeline can write, plus names it wrote before; a publish
# moves all of them into the previous generation, so none goes stale.
ROUTE_STEMS = ("A", "B8", *(f"C{n}" for n in (16, 32, 48, 64)), FILE_STEMS[REAL])
LEGACY_ROUTE_STEMS = ("real_south_col",)
STAGE_DIR = ROOT / ".phase3_staging"      # a run is written here first ...
PREVIOUS_DIR = ROOT / ".phase3_previous"  # ... and the run it replaces is kept here
CORRIDOR_M = 250.0         # corridor radius for the fastest-vs-real comparison


# ------------------------------------------------------------ searching ----

def endpoints(dem):
    """(start_rc, end_rc): the Base Camp pixel and the highest pixel."""
    x, y = to_utm(BASE_CAMP[1], BASE_CAMP[0])
    start = dem.rowcol(x[0], y[0])
    end = tuple(int(v) for v in np.unravel_index(np.argmax(dem.z), dem.z.shape))
    return start, end


def judged(dem, route, failures):
    """The judge's RouteStats, or None (and a failure) if the route is off the grid."""
    try:
        return judge(dem, route.x, route.y)
    except ValueError as e:
        failures.append(f"{route.name}: the judge rejected the route: {e}")
        return None


def check_search_route(dem, route, start_rc, end_rc, failures):
    """A search route must start and end at the endpoint pixel centres and
    must not touch its search window's edge."""
    for label, i, (r, c) in (("first", 0, start_rc), ("last", -1, end_rc)):
        px, py = dem.x[c], dem.y[r]
        if not (abs(route.x[i] - px) < 1e-6 and abs(route.y[i] - py) < 1e-6):
            failures.append(f"{route.name}: {label} vertex ({route.x[i]:.1f}, {route.y[i]:.1f}) "
                            f"is not the centre ({px:.1f}, {py:.1f}) of pixel {(r, c)}")
    if route.window_edge_hit:
        failures.append(f"{route.name}: the route touches its search-window edge "
                        f"(the window decided the route)")


def search(dem, start_rc, end_rc, n_dirs, failures, margin_m=MARGIN_M, name=None):
    """fastest_route, checked and judged: (Route, RouteStats | None)."""
    t0 = time.perf_counter()
    route = fastest_route(dem, start_rc, end_rc, n_dirs, margin_m=margin_m, name=name)
    check_search_route(dem, route, start_rc, end_rc, failures)
    stats = judged(dem, route, failures)
    print(f"  {route.name}: {len(route.x)} vertices, search {route.search_cost_h:.3f} h, "
          f"judged {stats.time_h:.3f} h ({time.perf_counter() - t0:.0f} s)"
          if stats else f"  {route.name}: not judged")
    return route, stats


def search_gap(route, stats):
    """|search cost - judged time| / judged time (NaN if either is missing or not finite)."""
    if route.search_cost_h is None or not stats.time_h:
        return math.nan
    return abs(route.search_cost_h - stats.time_h) / stats.time_h


def pair_detail(a, b, sa, sb, band):
    """Agreement of two routes, with the numbers behind it."""
    if sa is None or sb is None:
        return dict(a=a.name, b=b.name, ta=None, tb=None, share_ab=None, share_ba=None,
                    agree=False)
    return dict(a=a.name, b=b.name, ta=sa.time_h, tb=sb.time_h,
                share_ab=corridor_share(a, b), share_ba=corridor_share(b, a),
                agree=routes_agree(a, b, sa.time_h, sb.time_h, band))


def convergence_ladder(dem, start_rc, end_rc, routes, stats, failures):
    """C16 -> C32 -> C48 -> C64 until an adjacent pair agrees.

    Returns (incumbent, converged, gap, band, pairs). If no pair agrees, the
    incumbent is the largest neighbourhood, reported as provisional only.
    """
    def add(n):
        r, s = search(dem, start_rc, end_rc, n, failures)
        routes[r.name], stats[r.name] = r, s

    add(LADDER[0])
    c16, s16 = routes["C16"], stats["C16"]
    gap = search_gap(c16, s16) if s16 else math.nan
    band = tie_band(gap) if math.isfinite(gap) else tie_band(0.0)   # a failure is recorded below

    pairs, incumbent = [], None
    for n_a, n_b in zip(LADDER, LADDER[1:]):
        add(n_b)
        a, b = routes[f"C{n_a}"], routes[f"C{n_b}"]
        pairs.append(dict(n_a=n_a, n_b=n_b, **pair_detail(a, b, stats[a.name], stats[b.name], band)))
        if pairs[-1]["agree"]:
            incumbent = b.name
            break
    converged = incumbent is not None
    if not converged:
        incumbent = f"C{LADDER[-1]}"
        failures.append(f"not converged: C{LADDER[-2]} and C{LADDER[-1]} still disagree, so there "
                        f"is no single fastest route")
    for name in [f"C{n}" for n in LADDER if f"C{n}" in routes]:
        if not stats[name]:
            continue
        g = search_gap(routes[name], stats[name])
        if not math.isfinite(g) or g > MAX_SEARCH_GAP:
            failures.append(f"{name}: search cost {routes[name].search_cost_h:.4f} h vs judged "
                            f"{stats[name].time_h:.4f} h, gap "
                            + (f"{100 * g:.3f}% > {100 * MAX_SEARCH_GAP:g}%" if math.isfinite(g)
                               else "is not finite"))
    return incumbent, converged, gap, band, pairs


def window_check(dem, start_rc, end_rc, incumbent, routes, stats, band, failures):
    """Rerun the incumbent's neighbourhood on a wider window; it must agree."""
    n = int(incumbent[1:])
    wide, sw = search(dem, start_rc, end_rc, n, failures, margin_m=WIDE_MARGIN_M,
                      name=f"{incumbent} @ {WIDE_MARGIN_M:.0f} m")
    detail = pair_detail(routes[incumbent], wide, stats[incumbent], sw, band)
    if not detail["agree"]:
        failures.append(f"window check: {incumbent} rerun with a {WIDE_MARGIN_M:.0f} m margin "
                        f"does not agree with the {MARGIN_M:.0f} m route")
    return dict(route=wide, stats=sw, **detail)


def baselines(dem, start_rc, end_rc, routes, stats, failures):
    """B8 and A, checked and judged. Returns the note for A ('' or its failure)."""
    r, s = search(dem, start_rc, end_rc, 8, failures)
    routes[r.name], stats[r.name] = r, s
    a = route_baseline_pdf.pdf_route(dem, start_rc, end_rc, margin_m=MARGIN_M)
    if a is None:
        stats["A"] = None
        print(f"  A: no route ({route_baseline_pdf.last_failure})")
        return route_baseline_pdf.last_failure
    check_search_route(dem, a, start_rc, end_rc, failures)
    routes["A"], stats["A"] = a, judged(dem, a, failures)
    if stats["A"]:
        print(f"  A: {len(a.x)} vertices, search {a.search_cost_h:.3f} h, "
              f"judged {stats['A'].time_h:.3f} h")
    return a.note


def selection(incumbent, stats, band):
    """(winner, steps): the pre-fixed rule, and a line per challenger saying why."""
    times = {n: (s.time_h if s else None) for n, s in stats.items()}
    if times.get(incumbent) is None or not math.isfinite(times[incumbent]):
        return incumbent, ["incumbent has no finite judged time; no challenge possible"]
    winner = select_winner(incumbent, times, CHALLENGERS, band)
    steps, current = [], incumbent
    for c in CHALLENGERS:                      # explain select_winner's decisions
        t = times.get(c)
        if t is None or not math.isfinite(t):
            steps.append(f"{c}: no route or no finite judged time, skipped")
            continue
        limit = times[current] * (1.0 - band)
        if t < limit:
            steps.append(f"{c}: {t:.3f} h < {limit:.3f} h (= {current} {times[current]:.3f} h "
                         f"less {100 * band:.2f}%), replaces {current}")
            current = c
        else:
            steps.append(f"{c}: {t:.3f} h is not below {limit:.3f} h (= {current} "
                         f"{times[current]:.3f} h less {100 * band:.2f}%), {current} stays")
    assert current == winner
    return winner, steps


# ------------------------------------------------------- the real route ----

def load_real(dem, routes, stats, failures):
    """Waypoints, their validation rows, the judged mapped route, the
    waypoints' distances to it and its connector (first segment).

    A waypoint that fails its check (with the sharp-summit allowance where it
    applies) is a failure. One that fails only the raw check is "qualified":
    reported in the waypoint table and the summary, but it does not block
    outputs, since the markers are not part of any timed route."""
    wps = load_waypoints()
    digest = reference_digest(wps)
    if digest != MAPPED_ROUTE_SHA256:
        failures.append(f"mapped route: reference integrity: south_col_waypoints.csv does not match "
                        f"the frozen extraction (digest {digest[:12]}..., expected "
                        f"{MAPPED_ROUTE_SHA256[:12]}...); a reordered, dropped or moved row changes "
                        f"the mapped time. Rerun tools/check_osm_extraction.py")
    rows = validate_waypoints(dem, wps, tol_m=WAYPOINT_TOL_M)
    for w in rows:
        if not w.ok:
            failures.append(f"mapped route: waypoint {w.name!r} DEM {w.dem_m:.0f} m vs published "
                            f"{w.published_m:.0f} m (allowance {w.allowance_m:.0f} m) is outside "
                            f"the {WAYPOINT_TOL_M:.0f} m check")
    real = real_route(wps)              # raises (nothing written) if the track is missing
    routes[real.name], stats[real.name] = real, judged(dem, real, failures)
    conn = track_connectors(real)
    leg = judged(dem, Route("connector", real.x[:2], real.y[:2]), failures)
    conn["start_connector_time_h"] = leg.time_h if leg else None
    # How far each named waypoint lies from the route (they are markers, not vertices).
    named = [w for w in wps if w.published_alt_m is not None]
    nx, ny = to_utm(np.array([w.lon for w in named]), np.array([w.lat for w in named]))
    offsets = dict(zip([w.name for w in named],
                       map(float, distance_to_polyline(nx, ny, real.x, real.y))))
    return wps, rows, offsets, conn


def compare(dem, win, sw, real, sr, failures):
    """Fastest vs real: times, separation, corridor share, splits with heights,
    and the straight endpoint legs (search start -> real start, real end ->
    search end) judged like any route, for a like-for-like real time."""
    mean_m, max_m = separation(win, real)
    sp = split_points(win, real, CORRIDOR_M)
    z = dem_heights(dem, [p[1] for p in sp], [p[2] for p in sp])
    wt, rt = (sw.time_h if sw else None), (sr.time_h if sr else None)
    legs = {}
    for key, i0, i1 in (("start_leg", 0, 0), ("end_leg", -1, -1)):
        a, b = (win, real) if key == "start_leg" else (real, win)
        leg = Route(f"{key.replace('_', ' ')} (search start -> Base Camp)" if key == "start_leg"
                    else "end leg (Summit -> search end)", np.array([a.x[i0], b.x[i1]]), np.array([a.y[i0], b.y[i1]]))
        s = judged(dem, leg, failures)
        legs[f"{key}_time_h"] = s.time_h if s else None
        legs[f"{key}_length_m"] = s.length_m if s else None
    parts = [legs["start_leg_time_h"], rt, legs["end_leg_time_h"]]
    rt_legs = sum(parts) if all(p is not None for p in parts) else None
    start_in, end_in = endpoints_inside(win, real, CORRIDOR_M)
    return dict(
        winner_time_h=wt, real_time_h=rt,
        time_diff_h=(rt - wt) if wt is not None and rt is not None else None,  # real - fastest
        mean_sep_m=mean_m, max_sep_m=max_m,
        corridor_share=corridor_share(win, real),       # of the fastest route's length
        real_share=corridor_share(real, win),           # of the real route's length
        splits=[(k, x, y, float(zz)) for (k, x, y), zz in zip(sp, z)],
        start_offset_m=float(math.hypot(real.x[0] - win.x[0], real.y[0] - win.y[0])),
        end_offset_m=float(math.hypot(real.x[-1] - win.x[-1], real.y[-1] - win.y[-1])),
        **legs, real_time_with_legs_h=rt_legs,
        time_diff_with_legs_h=(rt_legs - wt) if wt is not None and rt_legs is not None else None,
        starts_inside=start_in, ends_inside=end_in,
    )


# ------------------------------------------------------------ reporting ----

def _f(v, fmt):
    return "-" if v is None else format(v, fmt)


def method_rows(out):
    """One dict per method: the results table."""
    rows = []
    for name, r in out["routes"].items():
        s = out["stats"][name]
        if name == "A" and r is None:
            note = f"no route: {out['a_note']}"
        elif name == REAL:
            note = ("mapped South Col route: OSM track traced from aggregated GPS activity, "
                    "Base Camp sampling site -> Summit, straight lines in plan view between "
                    "vertices")
        elif name == "A":
            note = out["a_note"]
        else:
            note = f"Dijkstra, {name[1:]} headings, directed Tobler edges"
        if name == out["incumbent"]:
            note += ("; incumbent" if out["winner"] is not None else
                     "; provisional incumbent" + ("" if out["converged"] else " (not converged)"))
        if out["winner"] is not None and name == out["winner"]:
            note += "; WINNER"
        rows.append(dict(
            method=name, judged_time_h=s.time_h if s else None,
            length_km=s.length_m / 1000 if s else None,
            length_3d_km=s.length_3d_m / 1000 if s else None,
            ascent_m=s.ascent_m if s else None, descent_m=s.descent_m if s else None,
            max_grade_25m_deg=s.max_grade_25m_deg if s else None,
            steep_terrain_share=s.steep_terrain_share if s else None,
            search_cost_h=r.search_cost_h if r is not None else None,
            vertices=len(r.x) if r is not None else None, note=note))
    return rows


def _table(header, rows):
    """A padded Markdown table (readable printed as well as rendered)."""
    cells = [header] + [[str(c).replace("|", "\\|") for c in row] for row in rows]   # | would split a cell
    w = [max(len(r[i]) for r in cells) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(c.ljust(w[i]) for i, c in enumerate(r)) + " |"
    return [line(cells[0]), "|" + "|".join("-" * (n + 2) for n in w) + "|"] + [line(r) for r in cells[1:]]


def comparison_lines(out):
    """The fastest-vs-mapped section of the report (only when there is a winner)."""
    cmp_ = out["comparison"]
    sw, sr = out["stats"][out["winner"]], out["stats"][REAL]
    L = [f"## Fastest ({out['winner']}) vs the mapped South Col route", "",
         f"- Judged time: fastest {_f(cmp_['winner_time_h'], '.3f')} h, mapped "
         f"{_f(cmp_['real_time_h'], '.3f')} h; mapped - fastest = "
         f"{_f(cmp_['time_diff_h'], '+.3f')} h.",
         f"- Horizontal separation: mean {cmp_['mean_sep_m']:.0f} m (both directions), "
         f"max {cmp_['max_sep_m']:.0f} m.",
         f"- Share of the fastest route's length within 250 m of the mapped route: "
         f"**{100 * cmp_['corridor_share']:.1f}%** (mapped route's within 250 m of the fastest: "
         f"{100 * cmp_['real_share']:.1f}%). This shows the corridors differ; it does not say "
         f"which omitted factors (icefall, crevasses, ropes, weather) explain the difference.",
         f"- Steep terrain crossed (> {STEEP_TERRAIN_DEG:.0f}° full slope): fastest "
         f"{_f(None if sw is None else 100 * sw.steep_terrain_share, '.1f')}% of its length, "
         f"mapped {_f(None if sr is None else 100 * sr.steep_terrain_share, '.1f')}%. The "
         f"fastest route's low along-path grade partly comes from traversing steep faces, "
         f"which Tobler's model times as easy walking.",
         f"- Endpoints differ: the mapped route starts at the Base Camp snow-sampling site, "
         f"{cmp_['start_offset_m']:.0f} m from the search start pixel, and ends at the published "
         f"summit, {cmp_['end_offset_m']:.0f} m from the highest DEM pixel. The times above are "
         f"for each route's own endpoints.",
         f"- Endpoint legs, straight lines timed by the same judge: search start -> Base Camp "
         f"{_f(cmp_['start_leg_length_m'], '.0f')} m, {_f(cmp_['start_leg_time_h'], '.3f')} h; "
         f"Summit -> search end {_f(cmp_['end_leg_length_m'], '.0f')} m, "
         f"{_f(cmp_['end_leg_time_h'], '.3f')} h. These are in addition to the mapped route's "
         f"own connector (below). Mapped route with both legs (like-for-like, same endpoints as "
         f"the fastest route): {_f(cmp_['real_time_with_legs_h'], '.3f')} h; mapped + legs - "
         f"fastest = {_f(cmp_['time_diff_with_legs_h'], '+.3f')} h.",
         "- The camps and landmarks (Camp 1-4, Balcony, South Summit) are reference markers, "
         "not route vertices; their distances to the route are in the marker table below.",
         ""]
    ends_out = [w for w, inside in (("starts", cmp_["starts_inside"]), ("ends", cmp_["ends_inside"]))
                if not inside]
    if ends_out:
        L += [f"The fastest route {' and '.join(ends_out)} outside the {CORRIDOR_M:.0f} m corridor "
              f"of the mapped route, so the table below "
              + ("opens with a rejoin" if not cmp_["starts_inside"] else "")
              + (" and " if len(ends_out) == 2 else "")
              + ("closes with a split" if not cmp_["ends_inside"] else "") + ".", ""]
    L += [f"Where the fastest route leaves (split) and rejoins the mapped route's "
          f"{CORRIDOR_M:.0f} m corridor:", ""]
    L += _table(["#", "kind", "easting (m)", "northing (m)", "DEM height (m)"],
                [[i + 1, k, f"{x:.0f}", f"{y:.0f}", f"{z:.0f}"]
                 for i, (k, x, y, z) in enumerate(cmp_["splits"])]) if cmp_["splits"] else ["none"]
    return L + [""]


def report_lines(dem, out):
    """The whole report as Markdown lines: printed, and saved as results.md."""
    (sr, sc), (er, ec) = out["start_rc"], out["end_rc"]
    win = out["window"]
    L = ["# Phase 3: fastest route from Base Camp to the summit", "",
         f"- Start: the pixel containing Base Camp ({BASE_CAMP[0]}° N, {BASE_CAMP[1]}° E), "
         f"row {sr}, col {sc}, DEM {dem.z[sr, sc]:.0f} m.",
         f"- End: the highest DEM pixel, row {er}, col {ec}, {dem.z[er, ec]:.0f} m.",
         "- Speed: Tobler v(s) = 6·exp(-3.5·|s + 0.05|) km/h on the signed grade in the "
         "direction of travel; no slope cap (except baseline A's 45°).",
         "- Every time below is the independent judge's (1 m resampling, bilinear heights). "
         "All times are modelled walking times on terrain alone: no hazards, ropes, weather, "
         "altitude or rest.", ""]
    qualified = [w for w in out["waypoints"] if w.status == "qualified"]
    if qualified:
        L += ["**Qualified reference check:** " + "; ".join(
            f"{w.name} reads {w.dem_m:.0f} m on the DEM against {w.published_m:.0f} m published, "
            f"raw difference {w.dem_m - w.published_m:+.0f} m, outside the "
            f"±{WAYPOINT_TOL_M:.0f} m check (raw check FAILED); within the sharp-summit allowance, "
            f"adjusted difference {w.dem_m - w.published_m + w.allowance_m:+.0f} m"
            for w in qualified) + ". The marker is not part of any timed route, so this changes "
            "no time.", ""]
    L += ["## Convergence ladder", "",
         f"Search window: the endpoints' bounding box plus {MARGIN_M:.0f} m. A pair agrees when "
         f"the judged times are within the tie band and each route has >= 90% of its length "
         f"within 250 m of the other.", ""]
    L += _table(["pair", "judged times (h)", "share of a within 250 m of b",
                 "share of b within 250 m of a", "agree"],
                [[f"{p['a']} vs {p['b']}", f"{_f(p['ta'], '.3f')} / {_f(p['tb'], '.3f')}",
                  _f(None if p['share_ab'] is None else 100 * p['share_ab'], '.1f') + "%",
                  _f(None if p['share_ba'] is None else 100 * p['share_ba'], '.1f') + "%",
                  "yes" if p["agree"] else "no"] for p in out["ladder_detail"]])
    L += ["", (f"Converged: incumbent **{out['incumbent']}** (the larger of the first agreeing pair)."
               if out["converged"] else
               f"**NOT converged**: {out['incumbent']} is provisional only."), ""]

    c16, s16 = out["routes"]["C16"], out["stats"]["C16"]
    L += ["## Tie band", ""]
    if s16 and not math.isfinite(out["gap"]):
        L += [f"C16 search cost {c16.search_cost_h} h vs judged {s16.time_h:.4f} h: the "
              f"search-vs-judge gap is not finite (a failure); band left at 1%.", ""]
    elif s16:
        L += [f"C16 search cost {c16.search_cost_h:.4f} h vs judged {s16.time_h:.4f} h: "
              f"search-vs-judge gap **{100 * out['gap']:.4f}%** (limit {100 * MAX_SEARCH_GAP:g}%).",
              f"Band = {'1% (gap below 0.5%)' if out['gap'] < 0.005 else '2 × gap (gap >= 0.5%)'}"
              f" = **{100 * out['band']:.2f}%**.", ""]
    else:
        L += ["C16 could not be judged; band left at 1%.", ""]

    L += ["## Window check", "",
          f"{out['incumbent']} rerun with a {WIDE_MARGIN_M:.0f} m margin ({win['b']}): judged "
          f"{_f(win['tb'], '.3f')} h vs {_f(win['ta'], '.3f')} h; corridor shares "
          f"{_f(None if win['share_ab'] is None else 100 * win['share_ab'], '.1f')}% / "
          f"{_f(None if win['share_ba'] is None else 100 * win['share_ba'], '.1f')}%: "
          f"**{'agree' if win['agree'] else 'DISAGREE'}**. Window-edge hits: "
          + (", ".join(n for n, r in out["search_routes"].items() if r.window_edge_hit) or "none")
          + " (of " + ", ".join(out["search_routes"]) + ").", ""]

    L += ["## Methods", ""]
    L += _table(["method", "judged time (h)", "length (km)", "ascent (m)",
                 "steepest 25 m grade along path (°)",
                 f"length on terrain > {STEEP_TERRAIN_DEG:.0f}° (%)", "search cost (h)", "note"],
                [[r["method"], _f(r["judged_time_h"], ".3f"), _f(r["length_km"], ".2f"),
                  _f(r["ascent_m"], ".0f"), _f(r["max_grade_25m_deg"], ".1f"),
                  _f(None if r["steep_terrain_share"] is None else 100 * r["steep_terrain_share"],
                     ".1f"),
                  _f(r["search_cost_h"], ".3f"), r["note"]] for r in method_rows(out)])
    L += ["", "Times: Tobler's speed uses the signed grade in the direction of travel on each "
          "judge step (<= 1 m). Two steepness summaries are reported beside them. *Along path*: "
          "the steepest grade sustained over any 25 m in the direction of travel. *Terrain > "
          f"{STEEP_TERRAIN_DEG:.0f}°*: the share of horizontal length crossing ground whose full "
          f"slope (gradient magnitude of the same bilinear surface) exceeds {STEEP_TERRAIN_DEG:.0f}°, "
          "whatever the direction of travel, sampled at the midpoint of every <= 1 m judge step "
          "and weighted by its length (a midpoint on a cell boundary uses the east/south cell). "
          "A traverse across a steep face scores a low along-path grade and a fast time; the "
          "second measure shows how much of each route does that.", ""]

    if out["winner"] is None:
        L += ["## No winner", "",
              "A search check failed (see FAILED CHECKS below), so the pipeline names no "
              "fastest route and makes no fastest-vs-mapped comparison. The measurements above "
              "are diagnostic only.", ""]
        L += [f"- {s}" for s in out["selection_steps"]] + [""]
    else:
        L += [f"## Winner: {out['winner']}", "",
              f"Rule fixed in advance: the incumbent ({out['incumbent']}) is challenged by "
              f"{' then '.join(CHALLENGERS)}; a challenger replaces the pick only if its judged "
              f"time is more than the {100 * out['band']:.2f}% band lower.", ""]
        L += [f"- {s}" for s in out["selection_steps"]] + [""]
        L += comparison_lines(out)

    conn = out["connector"]
    L += ["## Mapped route: what it is", "",
          "- Source: OpenStreetMap relation 17822898 'Everest South Col' v11, five member ways "
          "chained into one 611-vertex line traced from the Strava global heatmap (aggregated "
          "GPS activity). It is a reference corridor, not one expedition's trajectory, and "
          "carries no elapsed times.",
          f"- Extraction: source vertices 0-26 (in the camp area, before the Base Camp site's "
          f"projection onto the line) dropped; vertices 27-609 kept as the {conn['n_track']} "
          f"track rows; vertex 610 is the summit node 164979149, used as the Summit row. Each "
          f"row's way and node are in south_col_waypoints.csv.",
          f"- Start: the Base Camp snow-sampling site (Napper et al. 2020, Table 1), off the "
          f"line. The first segment, {conn['start_connector_m']:.0f} m, is a straight connector "
          f"to the mapped track, not part of the source; it takes "
          f"{_f(None if conn['start_connector_time_h'] is None else 60 * conn['start_connector_time_h'], '.1f')} "
          f"modelled minutes and is included in the mapped route's time. Last segment (last "
          f"kept vertex -> Summit, a source segment): {conn['end_segment_m']:.0f} m. Longest "
          f"segment between track vertices: {conn['max_track_segment_m']:.0f} m.",
          "- Heights along it are the DEM's; between vertices it is a straight line in plan view.",
          ""]

    L += ["## Mapped route: reference markers", "",
          f"DEM height (bilinear) vs published altitude; the check is ±{WAYPOINT_TOL_M:.0f} m. "
          f"For {', '.join(sorted(SHARP_SUMMITS))} the DEM reads ~110 m low at sharp summits, so "
          f"the gating check compares with published - {SUMMIT_DEFICIT_M:.0f} m; the raw check "
          f"is reported too. A marker that fails only the raw check is *qualified*: shown here, "
          f"but it does not block outputs (markers are not route vertices). 'Distance to route' "
          f"is each marker's horizontal distance to the mapped polyline.", ""]
    L += _table(["marker", "published (m)", "DEM (m)", "raw diff (m)",
                 f"raw ±{WAYPOINT_TOL_M:.0f} m", "allowance (m)", "adjusted diff (m)", "status",
                 "distance to route (m)", "note"],
                [[w.name, f"{w.published_m:.0f}", f"{w.dem_m:.0f}", f"{w.dem_m - w.published_m:+.0f}",
                  "pass" if w.raw_ok else "FAIL", f"{-w.allowance_m:.0f}" if w.allowance_m else "0",
                  f"{w.dem_m - w.published_m + w.allowance_m:+.0f}", w.status,
                  f"{out['waypoint_offsets'][w.name]:.0f}", MARKER_NOTES.get(w.name, "")]
                 for w in out["waypoints"]])
    named = [w for w in out["wps"] if w.published_alt_m is not None]
    L += ["", "## Mapped route: sources", ""]
    L += [f"- {s}" for s in dict.fromkeys(w.source for w in named)]
    L += [""]
    if out["failures"]:
        L += ["## FAILED CHECKS", ""] + [f"- {f}" for f in out["failures"]] + [""]
    return L


# -------------------------------------------------------------- writing ----

def _rel(path):
    """path relative to the project root when it is inside it (for messages)."""
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def owned_outputs():
    """{published path: path relative to a generation directory} for every
    file this pipeline owns (route CSVs including old names, results.csv,
    results.md, the three figures). Never south_col_waypoints.csv or any
    other file."""
    paths = {ROUTES_DIR / f"{s}.csv": f"routes/{s}.csv" for s in (*ROUTE_STEMS, *LEGACY_ROUTE_STEMS)}
    paths |= {ROUTES_DIR / n: f"routes/{n}" for n in ("results.csv", "results.md")}
    paths |= {FIG_DIR / n: f"figures/{n}" for n in FIGURES}
    return paths


def recover_pending_backup():
    """Finish or undo a publish an earlier run left unfinished in PREVIOUS_DIR.new
    (see publishing.recover_pending_backup): a committed one's replaced run
    becomes the previous generation; an uncommitted one's old files go back."""
    publishing.recover_pending_backup(PREVIOUS_DIR, owned_outputs(), _rel)


def publish(staged):
    """Move a complete staged run into place as one unit (see publishing.publish);
    the owned outputs and PREVIOUS_DIR are read at call time."""
    publishing.publish(staged, owned_outputs(), PREVIOUS_DIR, _rel)


def write_route_csv(dem, route, path):
    lon, lat = to_lonlat(route.x, route.y)
    z = dem_heights(dem, route.x, route.y)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "y", "lat", "lon", "z"])
        for row in zip(route.x, route.y, lat, lon, z):
            w.writerow([f"{row[0]:.3f}", f"{row[1]:.3f}", f"{row[2]:.7f}", f"{row[3]:.7f}",
                        f"{row[4]:.2f}"])
    print(f"wrote {_rel(path)}")


def write_results_csv(out, path):
    rows = method_rows(out)
    cmp_ = out["comparison"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(list(rows[0]))
        for r in rows:
            w.writerow(["" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)
                        for v in r.values()])
        w.writerow([])
        w.writerow(["comparison", "value"])
        for k, v in [("winner", out["winner"]), ("incumbent", out["incumbent"]),
                     ("tie_band", out["band"]), ("c16_search_judge_gap", out["gap"]),
                     *[(k, cmp_[k]) for k in ("winner_time_h", "real_time_h", "time_diff_h",
                                               "mean_sep_m", "max_sep_m", "corridor_share",
                                               "real_share", "start_offset_m", "end_offset_m",
                                               "start_leg_length_m", "start_leg_time_h",
                                               "end_leg_length_m", "end_leg_time_h",
                                               "real_time_with_legs_h",
                                               "time_diff_with_legs_h")]]:
            w.writerow([k, f"{v:.6g}" if isinstance(v, float) else ("" if v is None else v)])
        for i, (k, x, y, z) in enumerate(cmp_["splits"], 1):
            w.writerow([f"split_point_{i}", f"{k} x={x:.0f} y={y:.0f} z_dem={z:.0f}"])
        for k, v in out["connector"].items():
            w.writerow([f"mapped_{k}", f"{v:.6g}" if isinstance(v, float) else v])
        w.writerow([])
        w.writerow(["marker", "published_m", "dem_m", "raw_diff_m", "raw_ok", "allowance_m",
                    "adjusted_diff_m", "status", "distance_to_route_m", "note"])
        for c in out["waypoints"]:
            w.writerow([c.name, f"{c.published_m:.2f}", f"{c.dem_m:.2f}",
                        f"{c.dem_m - c.published_m:+.1f}", c.raw_ok, f"{c.allowance_m:.0f}",
                        f"{c.dem_m - c.published_m + c.allowance_m:+.1f}", c.status,
                        f"{out['waypoint_offsets'][c.name]:.1f}", MARKER_NOTES.get(c.name, "")])
    print(f"wrote {_rel(path)}")


def write_outputs(dem, out, lines):
    """Write the whole run to STAGE_DIR, check it is complete, then publish it.
    Any failure before publishing leaves the published outputs untouched."""
    shutil.rmtree(STAGE_DIR, ignore_errors=True)
    routes_dir, fig_dir = STAGE_DIR / "routes", STAGE_DIR / "figures"
    routes_dir.mkdir(parents=True)
    fig_dir.mkdir(parents=True)
    staged = {}
    try:
        for name, r in out["routes"].items():
            if r is not None:
                stem = f"{FILE_STEMS.get(name, name)}.csv"
                write_route_csv(dem, r, routes_dir / stem)
                staged[ROUTES_DIR / stem] = routes_dir / stem
        write_results_csv(out, routes_dir / "results.csv")
        (routes_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {_rel(routes_dir / 'results.md')}")
        for n in ("results.csv", "results.md"):
            staged[ROUTES_DIR / n] = routes_dir / n

        win, real = out["routes"][out["winner"]], out["routes"][REAL]
        methods = {n: r for n, r in out["routes"].items() if r is not None}
        plot_routes_map(dem, methods, out["winner"], out["wps"], fig_dir / FIGURES[0])
        camps = [(w.name, w.lat, w.lon) for w in out["wps"]
                 if w.published_alt_m is not None and w.name not in ("Base Camp", "Summit")]
        plot_routes_3d(dem, win, real, fig_dir / FIGURES[1], camps=camps)
        plot_profile(dem, win, real, fig_dir / FIGURES[2])
        for n in FIGURES:
            staged[FIG_DIR / n] = fig_dir / n

        missing = [str(_rel(p)) for p in staged.values() if not p.is_file() or p.stat().st_size == 0]
        if missing:
            raise RuntimeError(f"staged run is incomplete (missing or empty: {', '.join(missing)})")
        publish(staged)
    except RollbackFailed:
        raise                                  # its message says what is on disk
    except BaseException:
        print("writing failed: nothing published; the previous outputs are unchanged")
        raise
    finally:
        shutil.rmtree(STAGE_DIR, ignore_errors=True)


# ------------------------------------------------------------------ run ----

def run(dem, write: bool = True) -> dict:
    """Search, check, select, compare; write outputs only if every check passes."""
    failures, routes, stats = [], {}, {}
    start_rc, end_rc = endpoints(dem)
    print(f"start pixel {start_rc} ({dem.z[start_rc]:.0f} m), end pixel {end_rc} "
          f"({dem.z[end_rc]:.0f} m)\n")

    print("convergence ladder:")
    incumbent, converged, gap, band, pairs = convergence_ladder(
        dem, start_rc, end_rc, routes, stats, failures)
    print("window check:")
    window = window_check(dem, start_rc, end_rc, incumbent, routes, stats, band, failures)
    print("baselines:")
    a_note = baselines(dem, start_rc, end_rc, routes, stats, failures)
    search_routes = {**routes, window["b"]: window["route"]}
    search_failures = list(failures)     # ladder, window, endpoint/edge and gap checks, baselines
    if not search_failures:
        winner, steps = selection(incumbent, stats, band)
    else:                       # a rejected search names no fastest route: measurements only
        winner, steps = None, [f"no winner: {len(search_failures)} search check(s) failed, so no "
                               f"challenge was run and there is no fastest-vs-mapped comparison"]

    wps, wp_rows, wp_offsets, connector = load_real(dem, routes, stats, failures)
    if "A" not in routes:
        routes = {**{n: r for n, r in routes.items() if n != REAL}, "A": None, REAL: routes[REAL]}
    comparison = (compare(dem, routes[winner], stats[winner], routes[REAL], stats[REAL], failures)
                  if winner is not None else None)

    out = dict(winner=winner, incumbent=incumbent, stats=stats, converged=converged,
               ladder=[(p["n_a"], p["n_b"], p["agree"]) for p in pairs], band=band,
               failures=failures, comparison=comparison, gap=gap,
               routes=routes, ladder_detail=pairs, window=window, a_note=a_note,
               selection_steps=steps, waypoints=wp_rows, waypoint_offsets=wp_offsets, wps=wps,
               connector=connector,
               search_routes=search_routes,
               start_rc=start_rc, end_rc=end_rc)
    lines = report_lines(dem, out)
    print("\n" + "\n".join(lines))

    if failures:
        print(f"{len(failures)} check(s) failed; routes, results and figures NOT written.")
    elif write:
        print("all checks passed\n")
        write_outputs(dem, out, lines)
    return out


def main():
    # A console without UTF-8 (Windows cp1252) must not crash the report after the search.
    sys.stdout.reconfigure(errors="backslashreplace")
    code = pytest.main(["-q", str(ROOT / "tests"), "-k", "not pipeline"])
    if code != 0:
        print(f"tests failed (pytest exit code {int(code)}); nothing computed or written.")
        sys.exit(1)
    print()
    out = run(load_dem())
    sys.exit(1 if out["failures"] else 0)


if __name__ == "__main__":
    main()
