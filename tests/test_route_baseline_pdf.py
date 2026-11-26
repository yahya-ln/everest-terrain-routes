import numpy as np
import pytest

import route_baseline_pdf
from route_baseline_pdf import pdf_route


def test_flat_plane_straight(make_dem):
    dem = make_dem(np.full((40, 80), 1000.0))
    r = pdf_route(dem, (20, 10), (20, 70))
    assert r.name == "A"
    assert np.allclose(r.y, dem.y[20]) and len(r.x) == 61


def test_blocked_wall_forces_gap(make_dem):
    z = np.zeros((60, 60)); z[:, 30] = np.where(np.arange(60) == 45, 0.0, 1e4)   # wall with a gap at row 45
    dem = make_dem(z)
    r = pdf_route(dem, (10, 10), (10, 50))
    cols = np.round((r.x - dem.x[0]) / 25).astype(int)
    rows = np.round((dem.y[0] - r.y) / 25).astype(int)
    assert 45 in rows[cols == 30]


def test_blocked_endpoint_returns_none(make_dem):                               # Review Focus 5
    z = np.zeros((40, 40)); z[20, 20] = 900.0      # pixel (20, 21) gets slope 900/50 = 18, so it's blocked
    dem = make_dem(z)
    assert pdf_route(dem, (20, 21), (5, 5)) is None
    assert "blocked" in route_baseline_pdf.last_failure


def test_cost_is_direction_blind(make_dem):
    dem = make_dem(np.tile(0.1 * np.arange(80) * 25.0, (40, 1)))
    up, down = pdf_route(dem, (20, 10), (20, 50)), pdf_route(dem, (20, 50), (20, 10))
    assert up.search_cost_h == pytest.approx(down.search_cost_h, rel=1e-9)


def test_no_path_returns_none(make_dem):
    z = np.zeros((40, 40)); z[:, 20] = 1e4          # full-height wall, no gap
    dem = make_dem(z)
    assert pdf_route(dem, (10, 5), (10, 35)) is None
    assert route_baseline_pdf.last_failure == "no path under the slope limit"


def test_last_failure_resets_on_success(make_dem):
    dem = make_dem(np.zeros((20, 20)))
    route_baseline_pdf.last_failure = "stale"
    assert pdf_route(dem, (5, 2), (5, 15)) is not None
    assert route_baseline_pdf.last_failure == ""


def test_same_pixel_and_off_grid_raise(make_dem):
    dem = make_dem(np.zeros((20, 20)))
    with pytest.raises(ValueError, match="same pixel"):
        pdf_route(dem, (5, 5), (5, 5))
    with pytest.raises(ValueError, match="outside the grid"):
        pdf_route(dem, (5, 5), (5, 20))
