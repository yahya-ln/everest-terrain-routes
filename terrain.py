"""Shared constants and helpers for the Everest gradient-ascent project.

The height function f(x, y) lives in data/everest.tif: Copernicus GLO-30
heights (metres above the EGM2008 geoid) on a 25 m grid in UTM zone 45N.
Rows run north to south, so the y coordinate decreases with the row index.

For a slope in metres per metre with the right signs, pass the coordinates
to np.gradient rather than relying on its default unit spacing:

    dz_dy, dz_dx = np.gradient(dem.z, dem.y, dem.x)

The default np.gradient(dem.z) gives height change per pixel, and its first
component points south.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import rowcol as _rowcol
from rasterio.warp import transform as warp_transform

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
DEM_PATH = ROOT / "data" / "everest.tif"
FIG_DIR = ROOT / "figures"

# Working box in degrees (WGS84). Widened east and south from the original
# 27.85-28.10 N, 86.75-87.10 E so Makalu's massif is not cut by the edge.
# Still inside the four 1x1 degree tiles (27-29 N, 86-88 E).
BOX = dict(south=27.82, north=28.10, west=86.75, east=87.16)

GEO_CRS = "EPSG:4326"
UTM_CRS = "EPSG:32645"  # UTM zone 45N, covers 84-90 deg E
# Target pixel size in metres. The source grid at 28 N is 1 arcsec, about
# 27.3 m east-west by 30.9 m north-south. A target finer than both keeps
# every source sample: GDAL's bilinear widens (smooths) its kernel along any
# axis where the target is coarser than the source, so 30 m would blur the
# terrain east-west only and bias gradient directions.
RES = 25.0

# Reference points: (lat, lon, official height in m).
PEAKS = {
    "Everest": (27.9881, 86.9253, 8849),
    "Lhotse": (27.9617, 86.9331, 8516),
    "Makalu": (27.8897, 87.0889, 8485),
    "Nuptse": (27.9675, 86.8869, 7861),
}
BASE_CAMP = (28.0026, 86.8528)  # South Base Camp, approximate


@dataclass
class DEM:
    """A north-up height grid. Geometry comes from `transform`."""
    z: np.ndarray                # heights, row 0 = north edge
    transform: rasterio.Affine
    crs: str

    def __post_init__(self):
        t = self.transform
        if t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
            raise ValueError(f"expected a north-up grid with no rotation, got {t}")

    @property
    def x(self):
        """Easting of each column centre."""
        t = self.transform
        return t.c + (np.arange(self.z.shape[1]) + 0.5) * t.a

    @property
    def y(self):
        """Northing of each row centre (decreasing)."""
        t = self.transform
        return t.f + (np.arange(self.z.shape[0]) + 0.5) * t.e

    @property
    def res(self):
        return self.transform.a, -self.transform.e

    @property
    def extent(self):
        """(left, right, bottom, top) of the outer pixel edges, for imshow."""
        t = self.transform
        h, w = self.z.shape
        return (t.c, t.c + w * t.a, t.f + h * t.e, t.f)

    def rowcol(self, x, y):
        """(row, col) of the pixel containing the point (x, y)."""
        r, c = _rowcol(self.transform, x, y)
        return int(r), int(c)


def to_utm(lon, lat):
    xs, ys = warp_transform(GEO_CRS, UTM_CRS, np.atleast_1d(lon), np.atleast_1d(lat))
    return np.asarray(xs), np.asarray(ys)


def to_lonlat(x, y):
    lons, lats = warp_transform(UTM_CRS, GEO_CRS, np.atleast_1d(x), np.atleast_1d(y))
    return np.asarray(lons), np.asarray(lats)


def load_dem(path=DEM_PATH) -> DEM:
    with rasterio.open(path) as ds:
        return DEM(z=ds.read(1).astype(np.float64), transform=ds.transform, crs=str(ds.crs))
