"""Tests for the independent route judge."""
import math

import numpy as np
import pytest

from route_judge import judge

V0 = 6 * math.exp(-3.5 * 0.05)          # 5.0368 km/h on the flat


def test_flat_plane_straight_line(make_dem):
    dem = make_dem(np.full((60, 60), 1000.0))
    s = judge(dem, [dem.x[5], dem.x[45]], [dem.y[30]] * 2)
    assert s.length_m == pytest.approx(1000.0)
    assert s.time_h == pytest.approx(1.0 / V0, rel=1e-9)
    assert s.ascent_m == pytest.approx(0) and s.descent_m == pytest.approx(0)


def test_uniform_slope_is_direction_aware(make_dem):
    dem = make_dem(np.tile(0.1 * np.arange(60) * 25.0, (60, 1)))   # rises 0.1 m/m eastward
    east = judge(dem, [dem.x[5], dem.x[45]], [dem.y[30]] * 2)
    west = judge(dem, [dem.x[45], dem.x[5]], [dem.y[30]] * 2)
    assert east.time_h == pytest.approx(1.0 / (6 * math.exp(-3.5 * 0.15)), rel=1e-9)
    assert west.time_h == pytest.approx(1.0 / (6 * math.exp(-3.5 * 0.05)), rel=1e-9)
    assert east.ascent_m == pytest.approx(100.0) and west.descent_m == pytest.approx(100.0)
    assert east.max_grade_25m_deg == pytest.approx(math.degrees(math.atan(0.1)), abs=1e-6)
    assert east.length_3d_m == pytest.approx(math.hypot(1000, 100))


def test_step_size_does_not_change_time_on_planar_terrain(make_dem):
    dem = make_dem(np.tile(0.1 * np.arange(60) * 25.0, (60, 1)))
    xs, ys = [dem.x[5], dem.x[40], dem.x[40]], [dem.y[5], dem.y[30], dem.y[50]]
    assert judge(dem, xs, ys, 1.0).time_h == pytest.approx(judge(dem, xs, ys, 0.25).time_h, rel=1e-9)


def test_duplicate_vertices_are_harmless(make_dem):                       # Review Focus 4
    dem = make_dem(np.tile(0.1 * np.arange(60) * 25.0, (60, 1)))
    a = judge(dem, [dem.x[5], dem.x[45]], [dem.y[30]] * 2)
    b = judge(dem, [dem.x[5], dem.x[5], dem.x[45], dem.x[45]], [dem.y[30]] * 4)
    assert b.time_h == pytest.approx(a.time_h, rel=1e-12)


def test_off_grid_raises(make_dem):
    dem = make_dem(np.zeros((10, 10)))
    with pytest.raises(ValueError, match="outside"):
        judge(dem, [dem.x[0] - 1.0, dem.x[5]], [dem.y[5]] * 2)


def test_single_point_route_takes_zero_time(make_dem):
    dem = make_dem(np.zeros((10, 10)))
    assert judge(dem, [dem.x[3]], [dem.y[3]]).time_h == 0.0


@pytest.mark.parametrize("edge", ["west", "east", "north", "south"])
def test_vertex_just_past_the_grid_edge_raises(make_dem, edge):           # final review Important 2
    # 5e-7 m outside the pixel-centre extent passes the 1e-6 m bounds tolerance,
    # but the interpolator returns NaN there (verified on all four edges).
    dem = make_dem(np.zeros((10, 10)))
    e = 5e-7
    x, y = {"west": ([dem.x[0] - e, dem.x[5]], [dem.y[5]] * 2),
            "east": ([dem.x[5], dem.x[-1] + e], [dem.y[5]] * 2),
            "north": ([dem.x[5]] * 2, [dem.y[5], dem.y[0] + e]),
            "south": ([dem.x[5]] * 2, [dem.y[5], dem.y[-1] - e])}[edge]
    with pytest.raises(ValueError, match="outside the grid or NaN"):
        judge(dem, x, y)


def test_nan_height_in_the_dem_raises(make_dem):
    z = np.zeros((10, 10)); z[5, 5] = np.nan
    dem = make_dem(z)
    with pytest.raises(ValueError, match="NaN"):
        judge(dem, [dem.x[2], dem.x[8]], [dem.y[5]] * 2)


def test_mismatched_lengths_and_empty_route_raise(make_dem):              # final review Minor 7
    dem = make_dem(np.zeros((10, 10)))
    with pytest.raises(ValueError, match="length"):
        judge(dem, [dem.x[2], dem.x[5], dem.x[8]], [dem.y[5]] * 2)
    with pytest.raises(ValueError, match="empty"):
        judge(dem, [], [])


# ---- review 2026-11-24: steep-terrain share and the one-pass profile ----

from route_judge import STEEP_TERRAIN_DEG, judge_profile, terrain_slope_deg   # noqa: E402


def _plane(make_dem, deg, n=60):
    """A plane rising eastward at `deg` degrees on a 25 m grid."""
    return make_dem(np.tile(math.tan(math.radians(deg)) * 25.0 * np.arange(n), (n, 1)))


def test_terrain_slope_of_a_plane_is_its_tilt(make_dem):
    dem = _plane(make_dem, 50.0)
    s = terrain_slope_deg(dem, np.array([dem.x[3] + 7.0, dem.x[30], dem.x[-1]]),
                          np.array([dem.y[4] - 3.0, dem.y[30], dem.y[-1]]))
    assert s == pytest.approx([50.0, 50.0, 50.0], abs=1e-9)


def test_a_contour_traverse_of_a_steep_face_counts_as_steep_terrain(make_dem):
    dem = _plane(make_dem, 50.0)                               # steeper than the 45° threshold
    across = judge(dem, [dem.x[30]] * 2, [dem.y[5], dem.y[45]])  # due north: along the contour
    assert across.max_grade_25m_deg == pytest.approx(0.0, abs=1e-9)  # the along-path grade hides it
    assert across.steep_terrain_share == pytest.approx(1.0)
    assert across.time_h == pytest.approx(1.0 / V0, rel=1e-9)  # and Tobler times it as flat
    gentle = judge(_plane(make_dem, 30.0), [dem.x[30]] * 2, [dem.y[5], dem.y[45]])
    assert gentle.steep_terrain_share == 0.0
    assert STEEP_TERRAIN_DEG == 45.0


def test_steep_share_is_length_weighted(make_dem):
    z = np.zeros((60, 60))
    z[:, 30:] = math.tan(math.radians(60.0)) * 25.0 * np.arange(30)   # steep east half
    dem = make_dem(z)
    s = judge(dem, [dem.x[10], dem.x[50]], [dem.y[30]] * 2)          # 20 px flat, 20 px steep
    assert s.steep_terrain_share == pytest.approx(0.5, abs=1e-9)


def test_profile_matches_the_judge(make_dem):
    dem = make_dem(np.tile(0.1 * np.arange(60) * 25.0, (60, 1)) + np.arange(60)[:, None] * 3.0)
    xs = [dem.x[5], dem.x[5], dem.x[40], dem.x[20], dem.x[50]]
    ys = [dem.y[5], dem.y[5], dem.y[30], dem.y[50], dem.y[10]]
    h = judge_profile(dem, xs, ys)
    assert len(h) == len(xs) and h[0] == 0.0 and h[1] == 0.0       # duplicate vertex: no time
    assert np.all(np.diff(h) >= 0)
    assert h[-1] == pytest.approx(judge(dem, xs, ys).time_h, rel=1e-12)
    for i in range(1, len(xs)):                                      # each prefix is a judged route
        assert h[i] == pytest.approx(judge(dem, xs[:i + 1], ys[:i + 1]).time_h, rel=1e-12)
    assert list(judge_profile(dem, xs[:1], ys[:1])) == [0.0]
