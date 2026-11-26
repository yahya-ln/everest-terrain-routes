import numpy as np
import pytest

from route_search import Route
from route_compare import (
    densify, corridor_share, separation, split_points,
    routes_agree, tie_band, select_winner, distance_to_polyline, endpoints_inside,
)


def line(x0, y0, x1, y1, name="r"):
    return Route(name, np.array([x0, x1], float), np.array([y0, y1], float))


def test_corridor_share_parallel_lines():
    a, b = line(0, 0, 1000, 0), line(0, 200, 1000, 200)
    assert corridor_share(a, b) == pytest.approx(1.0)
    assert corridor_share(a, line(0, 300, 1000, 300)) == pytest.approx(0.0)


def test_corridor_share_partial():
    a = Route("a", np.array([0., 1000, 2000]), np.array([0., 0, 0]))
    b = Route("b", np.array([0., 1000, 1000]), np.array([0., 0, 1000]))
    assert corridor_share(a, b) == pytest.approx(0.625, abs=0.01)


def test_separation_and_splits():
    a = Route("a", np.array([0., 1000, 2000, 3000]), np.array([0., 0, 0, 0]))
    b = Route("b", np.array([0., 1000, 2000, 3000]), np.array([0., 0, 800, 0]))
    mean_m, max_m = separation(a, b)
    assert max_m == pytest.approx(800, abs=15) and 0 < mean_m < 800
    kinds = [k for k, _, _ in split_points(a, b)]
    assert kinds == ["split", "rejoin"]


def test_tie_band():
    assert tie_band(0.003) == 0.01 and tie_band(0.007) == pytest.approx(0.014)


def test_select_winner_needs_more_than_the_band():
    t = {"C16": 10.0, "B8": 9.95, "A": 9.85}
    assert select_winner("C16", t, ["B8", "A"], 0.01) == "A"
    t["A"] = 9.92
    assert select_winner("C16", t, ["B8", "A"], 0.01) == "C16"
    assert select_winner("C16", {"C16": 10.0, "A": None}, ["B8", "A"], 0.01) == "C16"


def test_routes_agree_requires_time_and_corridor():
    a, b = line(0, 0, 1000, 0), line(0, 100, 1000, 100)
    assert routes_agree(a, b, 1.0, 1.005, 0.01)
    assert not routes_agree(a, b, 1.0, 1.02, 0.01)
    assert not routes_agree(a, line(0, 400, 1000, 400), 1.0, 1.0, 0.01)


def test_densify_weights_sum_to_length_and_skip_duplicates():
    x, y, w = densify(np.array([0., 0, 100, 100]), np.array([0., 0, 0, 50]), 10.0)
    assert w.sum() == pytest.approx(150.0)
    assert np.all(np.hypot(np.diff(x), np.diff(y)) <= 10.0 + 1e-9)
    assert np.all(np.hypot(np.diff(x), np.diff(y)) > 0)


def test_single_point_route():
    p = Route("p", np.array([5.0]), np.array([5.0]))
    assert corridor_share(p, line(0, 0, 100, 0)) == 1.0
    assert corridor_share(p, line(0, 1000, 100, 1000)) == 0.0


def test_routes_agree_rejects_non_finite_or_non_positive_times():          # final review Important 2
    a, b = line(0, 0, 1000, 0), line(0, 100, 1000, 100)
    for ta, tb in [(1.0, float("nan")), (float("nan"), 1.0), (float("nan"), float("nan")),
                   (1.0, float("inf")), (0.0, 0.0), (-1.0, -1.0), (1.0, None)]:
        assert routes_agree(a, b, ta, tb, 0.01) is False, (ta, tb)


def test_select_winner_skips_non_finite_challengers():
    t = {"C64": 10.0, "B8": float("nan"), "A": 9.0}
    assert select_winner("C64", t, ["B8", "A"], 0.01) == "A"
    assert select_winner("C64", {"C64": 10.0, "B8": float("nan")}, ["B8"], 0.01) == "C64"
    assert select_winner("C64", {"C64": 10.0, "B8": float("-inf")}, ["B8"], 0.01) == "C64"


@pytest.mark.parametrize("t", [{"C64": float("nan"), "B8": 5.0}, {"C64": None, "B8": 5.0},
                               {"B8": 5.0}, {"C64": float("inf"), "B8": 5.0}])
def test_select_winner_raises_on_bad_incumbent_time(t):
    with pytest.raises(ValueError, match="incumbent"):
        select_winner("C64", t, ["B8"], 0.01)


def test_distance_to_polyline_is_point_to_segment():                        # final review Important 1
    xs, ys = np.array([0., 1000, 1000]), np.array([0., 0, 1000])
    d = distance_to_polyline(np.array([500., 1000, 1300, -30, 600]),
                             np.array([40., 500, 1200, -40, 600]), xs, ys)
    assert d == pytest.approx([40.0, 0.0, np.hypot(300, 200), 50.0, 400.0])


def test_endpoints_inside_corridor():                                       # final review Minor 4
    b = line(0, 0, 1000, 0)
    assert endpoints_inside(line(0, 100, 1000, 100), b) == (True, True)
    assert endpoints_inside(Route("a", np.array([0., 0, 1000]), np.array([600., 0, 0])), b) == (False, True)
    assert endpoints_inside(Route("a", np.array([0., 1000, 1000]), np.array([0., 0, 600])), b) == (True, False)
