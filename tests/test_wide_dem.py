"""Tests for the enlarged map (wide_dem.py) and Phase 1's box-aware build."""
import numpy as np
import pytest
import rasterio.transform

from phase1_terrain import build_dem
from terrain import BOX, DEM, load_dem
from wide_dem import (WIDE_BOX, base_offset_rc, build_wide_dem, overlap_max_diff_m,
                      overlap_slices)


def _grid(z, x0, y0, res=25.0):
    return DEM(z=np.asarray(z, float), transform=rasterio.transform.from_origin(x0, y0, res, res),
               crs="EPSG:32645")


def test_base_offset_and_identical_overlap():
    wide = _grid(np.arange(200.).reshape(20, 10), 1000.0, 5000.0)
    base = _grid(wide.z[5:15, 2:8], 1000.0 + 2 * 25, 5000.0 - 5 * 25)
    assert base_offset_rc(wide, base) == (5, 2)
    assert overlap_max_diff_m(wide, base) == 0.0


def test_overlap_reports_a_difference():
    wide = _grid(np.zeros((20, 10)), 0.0, 500.0)
    z = np.zeros((4, 4))
    z[1, 2] = 0.002
    assert overlap_max_diff_m(wide, _grid(z, 50.0, 400.0)) == pytest.approx(0.002)


def test_misaligned_or_outside_grids_raise():
    wide = _grid(np.zeros((20, 10)), 0.0, 500.0)
    with pytest.raises(ValueError, match="whole pixels"):
        base_offset_rc(wide, _grid(np.zeros((4, 4)), 10.0, 400.0))
    with pytest.raises(ValueError, match="share no pixel"):
        base_offset_rc(wide, _grid(np.zeros((4, 4)), 2500.0, 400.0))


def test_different_pixel_sizes_raise():
    wide = _grid(np.zeros((20, 10)), 0.0, 500.0)
    with pytest.raises(ValueError, match="pixel size"):
        base_offset_rc(wide, _grid(np.zeros((4, 4)), 50.0, 400.0, res=30.0))


def test_partial_overlap_uses_the_intersection():
    wide = _grid(np.arange(200.).reshape(20, 10), 1000.0, 5000.0)
    base = _grid(np.zeros((20, 10)), 1000.0 - 25.0, 5000.0)  # starts one column west of wide
    base.z[:, 1:] = wide.z[:, :9]
    base.z[:, 0] = 99999.0                                    # the unshared column must not count
    assert base_offset_rc(wide, base) == (0, -1)
    (wr, wc), (br, bc) = overlap_slices(wide, base)
    assert (wr, wc, br, bc) == (slice(0, 20), slice(0, 9), slice(0, 20), slice(1, 10))
    assert overlap_max_diff_m(wide, base) == 0.0


def test_partial_overlap_past_the_south_east_corner():
    wide = _grid(np.arange(200.).reshape(20, 10), 1000.0, 5000.0)
    base = _grid(np.full((10, 6), 99999.0), 1000.0 + 7 * 25, 5000.0 - 15 * 25)  # runs past south and east
    base.z[:5, :3] = wide.z[15:, 7:]
    assert base_offset_rc(wide, base) == (15, 7)
    (wr, wc), (br, bc) = overlap_slices(wide, base)
    assert (wr, wc, br, bc) == (slice(15, 20), slice(7, 10), slice(0, 5), slice(0, 3))
    assert overlap_max_diff_m(wide, base) == 0.0


def test_wide_box_only_moves_north():
    assert WIDE_BOX == dict(south=27.82, north=28.25, west=86.75, east=87.16)
    assert {k: v for k, v in WIDE_BOX.items() if k != "north"} == \
           {k: v for k, v in BOX.items() if k != "north"}


def test_pipeline_build_dem_reproduces_everest_tif():          # slow: real tiles
    dem, checks = build_dem(BOX)
    assert checks.failed == []
    assert np.array_equal(dem.z.astype("float32"), load_dem().z.astype("float32"))
    assert dem.transform == load_dem().transform


def test_pipeline_wide_dem_passes_and_matches_overlap(wide_build):   # slow: real tiles
    wide, failed = wide_build
    assert failed == []
    assert overlap_max_diff_m(wide, load_dem()) <= 0.001
    assert wide.transform.c == 475500.0 and wide.transform.f == 3124875.0 and wide.z.shape == (1903, 1607)
    (_, wc), (br, _) = overlap_slices(wide, load_dem())
    assert br == slice(0, 1239) and wc == slice(0, 1607)       # all base rows, all wide columns


def test_grids_in_different_coordinate_systems_raise():
    import rasterio.transform
    from terrain import DEM
    from wide_dem import base_offset_rc, overlap_max_diff_m
    t = rasterio.transform.from_origin(500_000.0, 3_100_000.0, 25.0, 25.0)
    z = np.zeros((5, 5))
    a, b = DEM(z=z, transform=t, crs="EPSG:32645"), DEM(z=z.copy(), transform=t, crs="EPSG:32646")
    with pytest.raises(ValueError, match="coordinate systems differ"):
        base_offset_rc(a, b)
    with pytest.raises(ValueError, match="coordinate systems differ"):
        overlap_max_diff_m(a, b)
    assert base_offset_rc(a, DEM(z=z, transform=t, crs="EPSG:32645")) == (0, 0)


def test_embed_wide_overwrites_the_shared_pixels_and_needs_the_whole_wide_grid():
    import rasterio.transform
    from terrain import DEM
    from wide_dem import EXPAND_BOX, WIDE_BOX, embed_wide
    wide = DEM(z=np.full((4, 5), 7.0), transform=rasterio.transform.from_origin(1000.0, 2000.0, 25.0, 25.0),
               crs="EPSG:32645")
    big = DEM(z=np.zeros((8, 9)), transform=rasterio.transform.from_origin(950.0, 2050.0, 25.0, 25.0),
              crs="EPSG:32645")
    emb, off, diff = embed_wide(big, wide)
    assert off == (2, 2) and diff == 7.0 and (emb.z[2:6, 2:7] == 7.0).all() and emb.z.sum() == 7.0 * 20
    assert (big.z == 0).all()                                        # the input is not modified
    with pytest.raises(ValueError, match="does not hold"):
        embed_wide(DEM(z=np.zeros((5, 9)), transform=big.transform, crs=big.crs), wide)
    assert all(EXPAND_BOX[k] < WIDE_BOX[k] for k in ("south", "west"))
    assert all(EXPAND_BOX[k] > WIDE_BOX[k] for k in ("north", "east"))
