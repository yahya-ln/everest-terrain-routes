"""The enlarged map for Phase 4: Phase 1's DEM builder run on a box extended north.

The box's west and east edges converge northward in UTM, so the wide grid is
not a superset of data/everest.tif: it is a few columns narrower. Shared pixels
are the intersection, computed by `overlap_slices`.
"""
import numpy as np
from rasterio.crs import CRS

from phase1_terrain import build_dem
from terrain import BOX, DEM, ROOT

WIDE_BOX = dict(BOX, north=28.25)
WIDE_DEM_PATH = ROOT / "data" / "everest_wide.tif"

_WHOLE_PIXEL_TOL = 1e-6  # in pixels


def base_offset_rc(wide: DEM, base: DEM) -> tuple[int, int]:
    """(row, col) in the wide grid of the base grid's pixel (0, 0); may be negative.
    Raises ValueError if the grids are in different coordinate systems: equal origins and
    pixel sizes only mean the same ground in a common CRS."""
    if CRS.from_user_input(wide.crs) != CRS.from_user_input(base.crs):
        raise ValueError(f"coordinate systems differ: wide {wide.crs}, base {base.crs}")
    if wide.res != base.res:
        raise ValueError(f"pixel size differs: wide {wide.res}, base {base.res}")
    (rx, ry) = wide.res
    dc = (base.transform.c - wide.transform.c) / rx
    dr = (wide.transform.f - base.transform.f) / ry
    if abs(dc - round(dc)) > _WHOLE_PIXEL_TOL or abs(dr - round(dr)) > _WHOLE_PIXEL_TOL:
        raise ValueError("grid origins are not whole pixels apart")
    r0, c0 = int(round(dr)), int(round(dc))
    h, w = wide.z.shape
    bh, bw = base.z.shape
    if r0 >= h or c0 >= w or r0 + bh <= 0 or c0 + bw <= 0:
        raise ValueError("the grids share no pixel")
    return r0, c0


def overlap_slices(wide: DEM, base: DEM):
    """(wide, base) index slices, each a (rows, cols) pair, of the shared pixels."""
    r0, c0 = base_offset_rc(wide, base)
    h, w = wide.z.shape
    bh, bw = base.z.shape
    r_lo, r_hi = max(r0, 0), min(r0 + bh, h)
    c_lo, c_hi = max(c0, 0), min(c0 + bw, w)
    return ((slice(r_lo, r_hi), slice(c_lo, c_hi)),
            (slice(r_lo - r0, r_hi - r0), slice(c_lo - c0, c_hi - c0)))


def overlap_max_diff_m(wide: DEM, base: DEM) -> float:
    """Largest absolute height difference over the pixels both grids cover."""
    ws, bs = overlap_slices(wide, base)
    return float(np.max(np.abs(wide.z[ws] - base.z[bs])))


def build_wide_dem() -> tuple[DEM, list[str]]:
    """Build the enlarged DEM; returns it and the names of failed checks."""
    dem, checks = build_dem(WIDE_BOX)
    return dem, list(checks.failed)


# ---- the expansion test (review 2026-11-25, item 1) ----------------------------------------
# A larger map around the wide one, from the same four tiles by the same builder. Its pixels
# shared with the wide map are overwritten with the wide map's heights, so the only change is
# the terrain beyond the wide map's edge.
EXPAND_BOX = dict(south=27.80, north=28.27, west=86.72, east=87.19)


def build_expanded_dem() -> tuple[DEM, list[str]]:
    """The expanded DEM (Phase 1's builder on EXPAND_BOX); returns it and the names of failed checks."""
    dem, checks = build_dem(EXPAND_BOX)
    return dem, list(checks.failed)


def embed_wide(expanded: DEM, wide: DEM) -> tuple[DEM, tuple[int, int], float]:
    """(expanded with the wide map's heights on every pixel they share, (row, col) of the wide
    grid's pixel (0, 0) in it, largest |expanded - wide| there before overwriting).
    Raises ValueError unless the expanded grid holds the whole wide grid (same CRS and pixel
    size, whole-pixel offsets)."""
    r0, c0 = base_offset_rc(expanded, wide)
    h, w = wide.z.shape
    eh, ew = expanded.z.shape
    if r0 < 0 or c0 < 0 or r0 + h > eh or c0 + w > ew:
        raise ValueError(f"the expanded grid ({eh} x {ew}) does not hold the whole wide grid ({h} x {w}) "
                         f"at offset ({r0}, {c0})")
    z = np.array(expanded.z, dtype=np.float64, copy=True)
    diff = float(np.max(np.abs(z[r0:r0 + h, c0:c0 + w] - wide.z)))
    z[r0:r0 + h, c0:c0 + w] = wide.z
    return DEM(z=z, transform=expanded.transform, crs=expanded.crs), (r0, c0), diff
