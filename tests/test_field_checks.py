"""field_checks.judge_sample: re-time random routes with the independent judge."""
import numpy as np
import pytest

from conftest import _dome, _rand_dem, ring_wall
from field_analysis import DIRECT, SUMMIT_AREA, Corridors, find_corridors, steep_share_field
import dataclasses
import math

import field_checks
from field_checks import (_edge_distance_m, edge_limited, expansion_changed, heading_agreement, judge_sample,
                          match_corridors, shrink_reach_m, touches_edge)
from time_field import TimeField, time_to_target


def _top(dem):
    return tuple(int(v) for v in np.unravel_index(np.argmax(dem.z), dem.z.shape))


def test_judge_sample_agrees_on_random_terrain(make_dem):
    dem = make_dem(_rand_dem(40, 40, 7))
    t = _top(dem)
    f = time_to_target(dem.z, 25.0, t, 64)
    rows = judge_sample(dem, f, steep_share_field(dem, f), n=50, seed=0, extra_rc=[(0, 0)])
    assert len(rows) == 51 and all(r.ok for r in rows), [r.detail for r in rows if not r.ok]
    assert rows[-1].rc == (0, 0)
    assert t not in [r.rc for r in rows[:-1]] and len({r.rc for r in rows[:-1]}) == 50
    print("max rel time gap", max(abs(r.search_h - r.judged_h) / r.judged_h for r in rows),
          "max steep gap", max(abs(r.steep_field - r.steep_judge) for r in rows))


def test_judge_sample_flags_a_wrong_time(make_dem):
    dem = make_dem(_rand_dem(30, 30, 8)); t = _top(dem)
    f = time_to_target(dem.z, 25.0, t, 16)
    f.hours[0, 0] *= 1.10
    rows = judge_sample(dem, f, steep_share_field(dem, f), n=0, extra_rc=[(0, 0)])
    assert len(rows) == 1 and not rows[0].ok and "time" in rows[0].detail


def test_judge_sample_flags_a_wrong_steep_share(make_dem):
    dem = make_dem(_rand_dem(30, 30, 8)); t = _top(dem)
    f = time_to_target(dem.z, 25.0, t, 16)
    s = steep_share_field(dem, f); s[0, 0] += 0.2
    rows = judge_sample(dem, f, s, n=0, extra_rc=[(0, 0)])
    assert not rows[0].ok and "steep" in rows[0].detail


def test_judge_sample_flags_a_broken_route(make_dem):
    dem = make_dem(_rand_dem(30, 30, 8)); t = _top(dem)
    f = time_to_target(dem.z, 25.0, t, 16)
    f.next_idx[0, 0] = -1                      # the route stops at the start, not at the target
    rows = judge_sample(dem, f, steep_share_field(dem, f), n=0, extra_rc=[(0, 0)])
    assert not rows[0].ok and "route" in rows[0].detail


def test_judge_sample_is_reproducible(make_dem):
    dem = make_dem(_rand_dem(30, 30, 9)); t = _top(dem)
    f = time_to_target(dem.z, 25.0, t, 16); s = steep_share_field(dem, f)
    a = [r.rc for r in judge_sample(dem, f, s, n=20)]
    assert a == [r.rc for r in judge_sample(dem, f, s, n=20)]
    assert a != [r.rc for r in judge_sample(dem, f, s, n=20, seed=1)]


# ---- edge reach, edge-limited mask, heading agreement -------------------------------------

def test_touches_edge_flags_the_ring_and_spares_interior_routes():
    f = time_to_target(_dome(41), 25.0, (20, 20), 16)          # radial routes straight to the centre
    m = touches_edge(f)
    assert m[0, :].all() and m[-1, :].all() and m[:, 0].all() and m[:, -1].all()
    assert not m[1:-1, 1:-1].any()


def test_touches_edge_follows_the_route_and_flags_unreachable_pixels():
    # 3 x 5 grid: (1, 1) -> (1, 2) -> (1, 3) -> the target (1, 4) on the east edge; the rest unreachable.
    hours = np.full((3, 5), np.inf)
    nxt = np.full((3, 5), -1, dtype=np.int32)
    hours[1, 1:4] = [3.0, 2.0, 1.0]; hours[1, 4] = 0.0          # target (1, 4) on the east edge
    nxt[1, 1], nxt[1, 2], nxt[1, 3] = 1 * 5 + 2, 1 * 5 + 3, 1 * 5 + 4
    f = TimeField(hours, nxt, (1, 4), 16, 25.0)
    m = touches_edge(f)
    assert m[1, 1] and m[1, 2] and m[1, 3]                     # their route ends on the ring
    assert m[0].all() and m[2].all()                           # unreachable: conservatively True


def test_shrink_reach_is_zero_on_a_symmetric_dome():
    z = _dome(81); t = (40, 40)
    full = time_to_target(z, 25.0, t, 16)
    shrunk = time_to_target(z[10:-10, 10:-10], 25.0, (30, 30), 16)
    assert shrink_reach_m(full, shrunk, 10) == 0.0


def test_shrink_reach_finds_a_shortcut_through_the_border():
    # One ramp, due north, crossing the 1375 m (55 px) cliff ring at row 5: inside the 10-px border.
    # The ring cuts the shrunk map's corners off, so their pixels lose their only easy way in.
    z = ring_wall(n=120, wall_r=55 * 25.0, ramps_deg=(0.0,))
    t = (60, 60)
    assert np.unravel_index(np.argmax(z), z.shape) == t
    full = time_to_target(z, 25.0, t, 16)
    shrunk = time_to_target(z[10:-10, 10:-10], 25.0, (t[0] - 10, t[1] - 10), 16)
    reach = shrink_reach_m(full, shrunk, 10)
    print("shortcut reach m", reach)
    assert 0.0 < reach <= 50 * 25.0


def test_shrink_reach_counts_a_lost_pixel_and_measures_from_the_shrunk_edge():
    full = TimeField(np.ones((7, 7)), np.zeros((7, 7), np.int32), (3, 3), 16, 25.0)
    full.hours[3, 3] = 0.0
    hs = np.ones((5, 5)); hs[2, 2] = 0.0
    hs[1, 2] = np.inf                                          # unreachable once shrunk: changed
    hs[0, 4] = 1.02                                            # 2% slower, but on the shrunk edge: 0 m
    shrunk = TimeField(hs, np.zeros((5, 5), np.int32), (2, 2), 16, 25.0)
    assert shrink_reach_m(full, shrunk, 1) == 25.0
    hs[1, 2] = 1.0099
    assert shrink_reach_m(full, shrunk, 1) == 0.0
    with pytest.raises(ValueError):
        shrink_reach_m(full, shrunk, 2)                        # shapes do not fit the border


def test_edge_limited_combines_touch_and_reach():
    f = time_to_target(_dome(41), 25.0, (20, 20), 16)
    m = edge_limited(f, 100.0)
    assert m[0, :].all() and m[:, 0].all() and m[3, 20]       # within 100 m (4 px) of the edge
    assert not m[20, 20]
    assert m[4, 20] and not m[5, 20]                           # <= reach_m, measured from the edge pixel


def test_heading_agreement_on_identical_runs_is_perfect():
    z = ring_wall(); t = np.unravel_index(np.argmax(z), z.shape)
    f = time_to_target(z, 25.0, t, 64); c = find_corridors(f)
    a = heading_agreement(f, f, c, c, np.zeros(z.shape, bool))
    assert a["time_share"] == 1.0 and a["corridor_share"] == 1.0 and a["worst_rel"] == 0.0


def test_heading_agreement_48_vs_64_on_the_ring_wall():
    z = ring_wall(); t = np.unravel_index(np.argmax(z), z.shape)
    f64, f48 = time_to_target(z, 25.0, t, 64), time_to_target(z, 25.0, t, 48)
    a = heading_agreement(f64, f48, find_corridors(f64), find_corridors(f48), np.zeros(z.shape, bool))
    print("48 vs 64", {k: a[k] for k in ("time_share", "worst_rel", "corridor_share")}, a["matching"])
    assert a["corridor_share"] >= 0.95 and a["time_share"] >= 0.99


def test_heading_agreement_matches_bearings_across_north_and_honours_the_mask():
    hours = np.array([[1.0, 2.0, 0.0, 1.0]])
    nxt = np.array([[2, 0, -1, 2]], dtype=np.int32)
    f64 = TimeField(hours, nxt, (0, 2), 64, 25.0)
    f48 = TimeField(hours * np.array([[1.0, 1.5, 1.0, 1.0]]), nxt, (0, 2), 48, 25.0)
    c64 = Corridors(np.array([[1, 0, SUMMIT_AREA, DIRECT]], np.int16), [180.0, 1.0], [5, 5], 500.0, 1)
    c48 = Corridors(np.array([[0, 1, SUMMIT_AREA, DIRECT]], np.int16), [359.0, 170.0], [5, 5], 500.0, 1)
    a = heading_agreement(f64, f48, c64, c48, np.zeros((1, 4), bool))
    assert a["matching"][0] == 1 and a["matching"][1] == 0     # 359 deg -> 1 deg, 170 deg -> 180 deg
    assert a["matching"][DIRECT] == DIRECT and a["matching"][SUMMIT_AREA] == SUMMIT_AREA
    assert a["corridor_share"] == 1.0                          # every compared pixel's mapped label agrees
    assert a["time_share"] == 2 / 3 and a["worst_rel"] == 0.5  # (0, 1): 3 h vs 2 h; the target is excluded
    mask = np.array([[False, True, False, False]])
    b = heading_agreement(f64, f48, c64, c48, mask)
    assert b["time_share"] == 1.0 and b["worst_rel"] == 0.0 and b["n_compared"] == 2


def test_heading_agreement_counts_a_pixel_finite_in_one_run_only_as_a_disagreement():
    hours = np.array([[1.0, 2.0, 0.0, 1.0, np.inf]])
    nxt = np.array([[2, 0, -1, 2, -1]], dtype=np.int32)
    f64 = TimeField(hours, nxt, (0, 2), 64, 25.0)
    h48 = hours.copy(); h48[0, 1] = np.inf                     # (0, 1) unreachable in the 48 run only
    f48 = TimeField(h48, nxt, (0, 2), 48, 25.0)
    lab = np.array([[0, 0, SUMMIT_AREA, DIRECT, DIRECT]], np.int16)
    c = Corridors(lab, [10.0], [5], 500.0, 1)
    a = heading_agreement(f64, f48, c, c, np.zeros((1, 5), bool))
    # compared: (0, 0), (0, 1), (0, 3); (0, 4) is unreachable in both and the target is excluded
    assert a["n_compared"] == 3 and a["n_finiteness_mismatch"] == 1
    assert a["time_share"] == 2 / 3 and a["corridor_share"] == 2 / 3 and a["worst_rel"] == np.inf
    f48b = TimeField(hours.copy(), nxt, (0, 2), 48, 25.0)       # the reverse: finite in the 48 run only
    f64b = TimeField(h48, nxt, (0, 2), 64, 25.0)
    b = heading_agreement(f64b, f48b, c, c, np.zeros((1, 5), bool))
    assert b["n_compared"] == 3 and b["time_share"] == 2 / 3 and b["corridor_share"] == 2 / 3
    m = heading_agreement(f64, f48, c, c, np.array([[False, True, False, False, False]]))
    assert m["n_compared"] == 2 and m["n_finiteness_mismatch"] == 0 and m["time_share"] == 1.0


@pytest.mark.parametrize("bad", [math.inf, math.nan])
def test_judge_sample_fails_a_non_finite_judged_time(make_dem, monkeypatch, bad):
    dem = make_dem(_rand_dem(30, 30, 8)); t = _top(dem)
    f = time_to_target(dem.z, 25.0, t, 16)
    real = field_checks.judge
    monkeypatch.setattr(field_checks, "judge", lambda *a, **k: dataclasses.replace(real(*a, **k), time_h=bad))
    rows = judge_sample(dem, f, steep_share_field(dem, f), n=0, extra_rc=[(0, 0)])
    assert not rows[0].ok and "non-finite" in rows[0].detail


def test_judge_sample_fails_a_non_finite_search_time(make_dem):
    dem = make_dem(_rand_dem(30, 30, 8)); t = _top(dem)
    f = time_to_target(dem.z, 25.0, t, 16)
    s = steep_share_field(dem, f)
    f.hours[0, 0] = math.inf                     # the tree still leads to the target
    rows = judge_sample(dem, f, s, n=0, extra_rc=[(0, 0)])
    assert not rows[0].ok and "cannot reach" in rows[0].detail   # route_rc already refuses it


def _one_row(h48_labels, b48, b64):
    """A one-row tree (target last) whose 64 labels are all corridor 0, against 48 labels."""
    n = len(h48_labels) + 1
    hours = np.array([[*([1.0] * (n - 1)), 0.0]])
    nxt = np.array([[*([n - 1] * (n - 1)), -1]], dtype=np.int32)
    f = TimeField(hours, nxt, (0, n - 1), 64, 25.0)
    c64 = Corridors(np.array([[*([0] * (n - 1)), SUMMIT_AREA]], np.int16), b64, [5] * len(b64), 500.0, 1)
    c48 = Corridors(np.array([[*h48_labels, SUMMIT_AREA]], np.int16), b48, [5] * len(b48), 500.0, 1)
    return heading_agreement(f, f, c64, c48, np.zeros((1, n), bool))


def test_an_opposite_48_corridor_is_not_matched_and_disagrees():
    """The review's case: one 64 corridor at 0 deg; 48 corridors at 0 and 180 deg."""
    a = _one_row([0, 1, 1], [0.0, 180.0], [0.0])
    assert a["matching"][0] == 0 and a["matching"][1] is None
    assert a["unmatched48"] == [1] and a["unmatched64"] == [] and a["split"] == {}
    assert a["n_corridor_ok"] == 1 and a["corridor_share"] == 1 / 3      # was 100% with nearest-bearing
    assert a["match_max_deg"] == pytest.approx(11.4592, abs=1e-4)


def test_corridor_matching_is_one_to_one_closest_first_within_the_arc():
    m, un64, split = match_corridors([355.0, 3.0], [0.0], 11.46)
    assert m == {0: None, 1: 0} and un64 == [] and split == {0: [0, 1]}   # 3 deg is nearer than 5 deg
    m, un64, _ = match_corridors([11.0, 200.0], [0.0, 209.0], 11.46)        # 11 and 9 deg: in range
    assert m == {0: 0, 1: 1} and un64 == []
    m, un64, _ = match_corridors([12.0], [0.0], 11.46)                    # 12 deg: beyond 100 m of arc
    assert m == {0: None} and un64 == [0]
    a = _one_row([0, 1, 1], [355.0, 3.0], [0.0])
    assert a["split"] == {0: [0, 1]} and a["unmatched48"] == [0] and a["corridor_share"] == 2 / 3


def test_the_published_bearing_pairs_still_match():
    m, un64, split = match_corridors([36.1, 166.6], [36.2, 166.6], 11.46)
    assert m == {0: 0, 1: 1} and un64 == [] and split == {}


# ---- the expansion test ----------------------------------------------------------------------

def _ditch_map(m=120, pad=15):
    """A gentle dome (summit at the centre) with a one-pixel 300 m-deep ditch along row pad + 10,
    from column 12 to column pad + 60: the ditch reaches 3 px past the inner map's west edge
    (inner map = rows and columns pad .. m - pad), and the ditch's east end is inside it."""
    z = _dome(m)
    z[pad + 10, 12:pad + 61] -= 300.0
    return z


def test_a_shortcut_outside_the_map_edge_is_caught_by_the_expansion_test_only():
    m, pad, res, b = 120, 15, 25.0, 10
    big = _ditch_map(m, pad)
    z = big[pad:m - pad, pad:m - pad]
    t = (m // 2 - pad, m // 2 - pad)
    full = time_to_target(z, res, t, 64)
    n = z.shape[0]
    shrunk = time_to_target(z[b:n - b, b:n - b], res, (t[0] - b, t[1] - b), 64)
    reach = shrink_reach_m(full, shrunk, b)
    mask = edge_limited(full, reach)
    exp = time_to_target(big, res, (t[0] + pad, t[1] + pad), 64)
    changed = expansion_changed(full, exp, (pad, pad))
    added = changed & ~mask
    # pixels north of the ditch near the west edge: inside the map they go round its east end,
    # on the larger map round its west end, outside the original edge
    assert added.any(), (reach, int(changed.sum()))
    assert not touches_edge(full)[added].any()                        # their in-map routes never touch the edge
    assert (_edge_distance_m(z.shape, res)[added] > reach).all()     # and they lie beyond D
    rows, _ = np.nonzero(added)
    assert rows.max() < 10                                           # all of them north of the ditch
    r, c = np.argwhere(added)[0]
    assert exp.hours[r + pad, c + pad] < 0.99 * full.hours[r, c]
    assert not changed[t]                                            # never the target


def test_expansion_changed_checks_its_inputs_and_counts_newly_reachable_pixels():
    z = _dome(40)
    t = (20, 20)
    f = time_to_target(z, 25.0, t, 16)
    big = np.pad(z, 5, mode="edge")
    e = time_to_target(big, 25.0, (25, 25), 16)
    assert not expansion_changed(f, e, (5, 5)).any()                 # same terrain, nothing outside helps
    with pytest.raises(ValueError, match="target"):
        expansion_changed(f, e, (4, 5))
    with pytest.raises(ValueError, match="does not hold"):
        expansion_changed(f, e, (5, 20))
    f.hours[0, 0] = np.inf                                           # unreachable in the map, finite outside
    assert expansion_changed(f, e, (5, 5))[0, 0]
