"""Backward search engine: time_field.time_to_target and route_rc."""
import math

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from conftest import _rand_dem
from route_search import edge_times_h, fastest_route, neighbourhood
from time_field import route_rc, time_to_target

V0 = 6 * math.exp(-3.5 * 0.05)


@pytest.mark.parametrize("n", [16, 64])
def test_backward_field_equals_scipy_on_the_reversed_graph(n):
    z = _rand_dem(30, 40, 1)
    src, dst, hrs = edge_times_h(z, 25.0, neighbourhood(n))
    g = coo_matrix((hrs, (dst, src)), shape=(z.size, z.size)).tocsr()     # reversed edges
    target = np.unravel_index(np.argmax(z), z.shape)
    ref = dijkstra(g, directed=True, indices=target[0] * z.shape[1] + target[1])
    f = time_to_target(z, 25.0, target, n)
    assert np.allclose(f.hours.ravel(), ref, rtol=1e-9, atol=0)


def test_field_time_equals_phase3_forward_search(make_dem):
    dem = make_dem(_rand_dem(40, 50, 2))
    target = np.unravel_index(np.argmax(dem.z), dem.z.shape)
    f = time_to_target(dem.z, 25.0, target, 64)
    r = fastest_route(dem, (3, 4), target, 64, margin_m=1e6)
    assert f.hours[3, 4] == pytest.approx(r.search_cost_h, rel=1e-9)


def test_route_follows_next_to_the_target_and_sums_to_the_time():
    z = _rand_dem(30, 40, 3); target = np.unravel_index(np.argmax(z), z.shape)
    f = time_to_target(z, 25.0, target, 64)
    rows, cols = route_rc(f, (2, 2))
    assert (rows[0], cols[0]) == (2, 2) and (rows[-1], cols[-1]) == tuple(target)
    hs = f.hours[rows, cols]
    assert np.all(np.diff(hs) < 0) and hs[-1] == 0.0


def test_flat_plane_time_along_an_axis():
    f = time_to_target(np.full((5, 60), 100.0), 25.0, (2, 0), 64)
    assert f.hours[2, 40] == pytest.approx(1.0 / V0, rel=1e-12)          # 1000 m due west


def test_route_from_the_target_is_one_vertex():
    z = _rand_dem(10, 10, 4); t = np.unravel_index(np.argmax(z), z.shape)
    f = time_to_target(z, 25.0, t, 16)
    rows, cols = route_rc(f, t)
    assert list(rows) == [t[0]] and list(cols) == [t[1]] and f.next_idx[t] == -1
    with pytest.raises(ValueError, match="outside"):
        route_rc(f, (10, 0))


def test_reruns_are_identical():                                         # Review Focus 4
    z = np.round(_rand_dem(25, 25, 5))        # rounded heights make equal-time ties likely
    t = np.unravel_index(np.argmax(z), z.shape)
    a, b = time_to_target(z, 25.0, t, 64), time_to_target(z, 25.0, t, 64)
    assert np.array_equal(a.next_idx, b.next_idx) and np.array_equal(a.hours, b.hours)
