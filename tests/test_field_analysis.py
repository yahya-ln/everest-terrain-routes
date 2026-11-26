"""Flow and corridors on the search tree: field_analysis.upstream_area, crossing_steps, find_corridors."""
import numpy as np
import pytest

from conftest import ring_wall, _rand_dem  # noqa: F401
from field_analysis import DIRECT, SUMMIT_AREA, crossing_steps, find_corridors, upstream_area
from time_field import TimeField, time_to_target


def test_upstream_area_on_a_chain():
    f = TimeField(hours=np.array([[3., 2., 1., 0.]]), next_idx=np.array([[1, 2, 3, -1]], np.int32),
                  target_rc=(0, 3), n_dirs=16, res_m=25.0)
    assert upstream_area(f).tolist() == [[1, 2, 3, 4]]


@pytest.mark.parametrize("n_dirs", [48, 64])
def test_ring_wall_gives_three_corridors_at_the_ramps(n_dirs):
    z = ring_wall(); t = np.unravel_index(np.argmax(z), z.shape)
    c = find_corridors(time_to_target(z, 25.0, t, n_dirs))
    assert len(c.bearings_deg) == 3
    for got, want in zip(sorted(c.bearings_deg), (30.0, 150.0, 270.0)):
        assert abs((got - want + 180) % 360 - 180) <= 10.0
    assert (c.label[100, 100] == SUMMIT_AREA) and (c.label[0, 100] >= 0)


def test_last_entry_is_used():
    # 1 x 7 line, target at col 3, res 400 m, radius 450 m: inside = cols 2, 3, 4.
    # Pixel 0's route: 0 -> 1 (outside) -> 5 (outside) -> 4 (inside) -> 3 (target).
    nxt = np.array([[1, 5, 3, -1, 3, 4, 5]], np.int32)
    hrs = np.array([[5., 4., 1., 0., 1., 3., 4.]])
    f = TimeField(hours=hrs, next_idx=nxt, target_rc=(0, 3), n_dirs=16, res_m=400.0)
    assert crossing_steps(f, radius_m=450.0)[0, 0] == 5    # last outside->inside step is 5 -> 4, not 1 -> ...


def test_corridors_merge_across_north():                                  # Review Focus 3
    z = ring_wall(ramps_deg=(0.0,)); t = np.unravel_index(np.argmax(z), z.shape)
    c = find_corridors(time_to_target(z, 25.0, t, 64))
    assert len(c.bearings_deg) == 1
    assert min(c.bearings_deg[0], 360 - c.bearings_deg[0]) <= 10.0


def _north_next(a, b):
    """Next offset in the 'north frame' of _two_trunks (offsets in pixels from the target), or None at the target."""
    if (a, b) == (0, 0):
        return None
    if a * a + b * b <= 400 or a > -20:      # inside the 20 px (500 m) circle, or off the top block: straight in
        return (0, 0)
    if b == 0:
        return (a + 1, 0)                     # a short chain down column 0: flow 10, below the 1% trunk threshold
    s = -1 if b < 0 else 1
    return (a + 1, s) if b == s else (a, s)  # feed sideways into column -1 / +1, then run down it to the circle


def _two_trunks(quarter_turns):
    """61 x 61 TimeField, res 25 m, target in the middle. Two trunks of 330 px each run down column
    offsets -1 and +1 and enter the 500 m circle at bearings ~357.1 and ~2.9 deg; quarter_turns rotates
    the whole construction clockwise by 90 deg steps. hours is distance-based, so it falls along every route."""
    n, t, res = 61, 30, 25.0
    hours = np.empty((n, n))
    nxt = np.empty((n, n), np.int32)
    for r in range(n):
        for c in range(n):
            a, b = r - t, c - t
            for _ in range(quarter_turns):
                a, b = -b, a                  # real offset -> north frame
            q = _north_next(a, b)
            hours[r, c] = np.hypot(r - t, c - t) * res / 4000.0
            if q is None:
                nxt[r, c] = -1
                continue
            qa, qb = q
            for _ in range(quarter_turns):
                qa, qb = qb, -qa              # north frame -> real offset
            nxt[r, c] = (t + qa) * n + (t + qb)
    return TimeField(hours=hours, next_idx=nxt, target_rc=(t, t), n_dirs=16, res_m=res)


def test_trunk_crossings_straddling_north_merge():                         # Review Focus 3
    c = find_corridors(_two_trunks(0))
    assert len(c.bearings_deg) == 1
    tb = c.trunk_bearings_deg[0]
    assert len(tb) == 2 and sum(b > 180 for b in tb) == 1 and sum(b < 180 for b in tb) == 1
    assert abs((c.bearings_deg[0] + 180) % 360 - 180) <= 2.0
    east = find_corridors(_two_trunks(1))                                  # control: the same pair at ~90 +- 3 deg
    assert len(east.bearings_deg) == 1 and len(east.trunk_bearings_deg[0]) == 2
    assert abs(east.bearings_deg[0] - 90.0) <= 2.0


def test_unreachable_pixels_are_labelled_by_geometry():
    # 1 x 4 line, target at col 1, res 400 m, radius 450 m: inside = cols 0, 1, 2. Cols 0 and 3 unreachable.
    f = TimeField(hours=np.array([[np.inf, 0., 1., np.inf]]), next_idx=np.array([[-1, -1, 1, -1]], np.int32),
                  target_rc=(0, 1), n_dirs=16, res_m=400.0)
    assert upstream_area(f).tolist() == [[0, 2, 1, 0]]
    c = find_corridors(f, radius_m=450.0)
    assert c.label.tolist() == [[SUMMIT_AREA, SUMMIT_AREA, SUMMIT_AREA, DIRECT]]


# ---- steep_share_field ------------------------------------------------------------------

def test_steep_share_is_zero_on_gentle_terrain(make_dem):
    import math
    from field_analysis import steep_share_field
    gentle = make_dem(np.tile(np.arange(40) * 25 * math.tan(math.radians(20)), (40, 1)))
    t = (20, 39)
    s = steep_share_field(gentle, time_to_target(gentle.z, 25.0, t, 16))
    assert s.dtype == np.float32 and s.shape == (40, 40)
    assert s.max() == 0.0 and s[t] == 0.0


def test_steep_share_on_a_50_degree_face_matches_the_judge(make_dem):
    import math
    from field_analysis import steep_share_field
    from route_judge import judge
    from time_field import route_rc
    dem = make_dem(np.tile(np.arange(40) * 25 * math.tan(math.radians(50)), (40, 1)))
    t = (20, 39)
    f = time_to_target(dem.z, 25.0, t, 16)
    s = steep_share_field(dem, f)
    assert s[t] == 0.0
    start = (20, 0)
    rows, cols = route_rc(f, start)
    want = judge(dem, dem.x[cols], dem.y[rows]).steep_terrain_share
    assert s[start] >= 0.99 and abs(float(s[start]) - want) <= 0.01


def test_steep_share_is_nan_where_unreachable_and_matches_the_judge_on_random_terrain(make_dem):
    from field_analysis import steep_share_field
    from route_judge import judge
    from time_field import route_rc
    z = _rand_dem(40, 40, 3) * 4.0                 # steepened so that some steps are steep
    dem = make_dem(z)
    t = np.unravel_index(np.argmax(z), z.shape)
    f = time_to_target(z, 25.0, t, 16)
    s = steep_share_field(dem, f)
    assert np.isfinite(s).all() and 0.0 < s.max() <= 1.0
    worst = 0.0
    for rc in [(0, 0), (39, 0), (0, 39), (20, 5), (35, 30)]:
        rows, cols = route_rc(f, rc)
        worst = max(worst, abs(float(s[rc]) - judge(dem, dem.x[cols], dem.y[rows]).steep_terrain_share))
    assert worst <= 1e-3, worst
    leaf = next(p for p in range(z.size) if p != t[0] * 40 + t[1] and not (f.next_idx == p).any())
    r, c = divmod(leaf, 40)                        # a pixel no route passes through, made unreachable
    f.hours[r, c] = np.inf; f.next_idx[r, c] = -1
    assert np.isnan(steep_share_field(dem, f)[r, c])
