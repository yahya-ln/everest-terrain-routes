"""Tests for route_search: headings, directed edge times and the Dijkstra search."""
import math

import numpy as np
import pytest
import scipy
import scipy.ndimage

import route_judge
import route_search
from route_judge import judge
from route_search import fastest_route, neighbourhood


def test_neighbourhood_sizes_and_symmetry():
    for n in (8, 16, 32, 48, 64):
        off = neighbourhood(n)
        assert len(off) == n and len({tuple(o) for o in off}) == n
        assert {tuple(-o) for o in off} == {tuple(o) for o in off}
        assert all(math.gcd(abs(a), abs(b)) == 1 for a, b in off)
    assert {tuple(o) for o in neighbourhood(16)} - {tuple(o) for o in neighbourhood(8)} == {
        (1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)}
    with pytest.raises(ValueError):
        neighbourhood(12)


def test_speed_models_match_judge():
    s = np.linspace(-2, 2, 401)
    assert np.array_equal(route_search.tobler_kmh(s), route_judge.tobler_kmh(s))


def test_flat_plane_route_is_straight_and_exact(make_dem):
    dem = make_dem(np.full((40, 80), 1000.0))
    r = fastest_route(dem, (20, 10), (20, 70), n_dirs=16)
    assert np.allclose(r.y, dem.y[20])                                   # stays on the row
    assert r.search_cost_h == pytest.approx(1.5 / (6 * math.exp(-0.175)), rel=1e-9)


def test_reverse_asymmetry_on_slope(make_dem):
    dem = make_dem(np.tile(0.1 * np.arange(80) * 25.0, (40, 1)))
    up = fastest_route(dem, (20, 10), (20, 50), n_dirs=16)
    down = fastest_route(dem, (20, 50), (20, 10), n_dirs=16)
    assert up.search_cost_h == pytest.approx(1.0 / (6 * math.exp(-3.5 * 0.15)), rel=1e-9)
    assert down.search_cost_h == pytest.approx(1.0 / (6 * math.exp(-3.5 * 0.05)), rel=1e-9)


def test_steep_slope_makes_switchbacks(make_dem):
    # 45-degree slope rising northward (toward row 0): z = 25 m per row.
    dem = make_dem(np.tile((np.arange(120)[::-1] * 25.0)[:, None], (1, 120)))
    r = fastest_route(dem, (100, 60), (20, 60), n_dirs=16, margin_m=1500)
    straight = judge(dem, [dem.x[60]] * 2, [dem.y[100], dem.y[20]])
    mine = judge(dem, r.x, r.y)
    assert mine.time_h < 0.5 * straight.time_h
    assert mine.length_m > 1.5 * straight.length_m


def test_search_cost_agrees_with_judge_on_rough_terrain(make_dem):
    rng = np.random.default_rng(0)
    z = scipy.ndimage.gaussian_filter(rng.normal(0, 400, (120, 120)), 4) + 5000
    dem = make_dem(z)
    r = fastest_route(dem, (100, 10), (15, 105), n_dirs=16)
    assert r.search_cost_h == pytest.approx(judge(dem, r.x, r.y).time_h, rel=0.02)


def test_more_directions_never_slower_on_graph(make_dem):
    z = scipy.ndimage.gaussian_filter(np.random.default_rng(1).normal(0, 300, (100, 100)), 3)
    dem = make_dem(z + 4000)
    c = [fastest_route(dem, (90, 5), (8, 92), n_dirs=n).search_cost_h for n in (8, 16, 32)]
    assert c[1] <= c[0] * (1 + 1e-9) and c[2] <= c[1] * (1 + 1e-9)


def test_bad_endpoints_raise(make_dem):                                      # Review Focus 1
    dem = make_dem(np.zeros((20, 20)))
    with pytest.raises(ValueError, match="same"):
        fastest_route(dem, (5, 5), (5, 5), n_dirs=8)
    with pytest.raises(ValueError, match="outside"):
        fastest_route(dem, (5, 5), (25, 5), n_dirs=8)


def test_window_edge_hit_is_flagged(make_dem):                              # Review Focus 2
    r, c = np.mgrid[0:80, 0:80]
    dem = make_dem(3000.0 * np.exp(-((r - 40) ** 2 + (c - 40) ** 2) / (2 * 8.0 ** 2)))  # a dome between start and end
    tight = fastest_route(dem, (40, 25), (40, 55), n_dirs=16, margin_m=125)  # 5 px: detour squeezed to the border
    loose = fastest_route(dem, (40, 25), (40, 55), n_dirs=16, margin_m=1500) # clipped to the grid border, which doesn't count
    assert tight.window_edge_hit and not loose.window_edge_hit
