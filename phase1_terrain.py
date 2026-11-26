"""Phase 1: build the height function f(x, y) for the Everest massif.

Steps:
  1. Merge the four Copernicus GLO-30 tiles into one lat/lon mosaic. The
     crop bounds are snapped outward to the tiles' own pixel edges, so the
     merge copies samples exactly and never resamples them.
  2. Reproject the mosaic to UTM 45N on a 25 m grid (bilinear, exact
     coordinate transform) and crop to the largest axis-aligned rectangle
     inside the lat/lon box.
  3. Check everything in memory: the mosaic equals the raw tiles, the DEM
     equals a bilinear sample of the mosaic (including along the seams), no
     missing pixels, the box fits, and Everest's height and position.
  4. Only if every check passes: write data/everest.tif (via a temporary
     file) and draw the hillshade and contour figures.

    python phase1_terrain.py
"""
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LightSource
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject
from scipy.interpolate import RegularGridInterpolator

from terrain import (BASE_CAMP, BOX, DEM, DEM_PATH, FIG_DIR, GEO_CRS, PEAKS, RAW_DIR,
                     RES, UTM_CRS, load_dem, to_lonlat, to_utm)

BUFFER_DEG = 0.02  # margin around the box so reprojection never samples off the edge

# Check tolerances.
SOURCE_MAX_ABS_M = 0.05      # DEM vs independent bilinear sample of the mosaic
BOX_MAX_GAP_KM = 1.0         # crop rectangle vs lat/lon box, on every side
SUMMIT_MAX_OFFSET_M = 200    # highest pixel vs published Everest summit position
# A 30 m grid averages away the top of a sharp summit, so the highest pixel
# reads low. Allow up to 150 m below the official height, never above it.
SUMMIT_MAX_DEFICIT_M = 150
PEAK_SEARCH_M = 500


# ---------------------------------------------------------------- build ----

def open_tiles():
    tiles = sorted(RAW_DIR.glob("Copernicus_DSM_COG_10_*_DEM.tif"))
    if len(tiles) != 4:
        raise SystemExit(f"expected 4 tiles in {RAW_DIR}, found {len(tiles)}")
    srcs = [rasterio.open(p) for p in tiles]
    t0 = srcs[0].transform
    for s in srcs:
        t = s.transform
        if s.crs.to_string() != GEO_CRS or (t.a, t.e) != (t0.a, t0.e):
            raise SystemExit(f"{s.name}: unexpected CRS or resolution")
        # Every tile must sit on the same pixel lattice as the first.
        for off in ((t.c - t0.c) / t0.a, (t.f - t0.f) / t0.e):
            if abs(off - round(off)) > 1e-6:
                raise SystemExit(f"{s.name}: not on the same pixel grid as {srcs[0].name}")
    return srcs


def snap_outward(t, west, south, east, north):
    """Expand (west, south, east, north) to the pixel edges of transform t."""
    a, e = t.a, -t.e
    c0 = math.floor((west - t.c) / a + 1e-9)
    c1 = math.ceil((east - t.c) / a - 1e-9)
    r0 = math.floor((t.f - north) / e + 1e-9)
    r1 = math.ceil((t.f - south) / e - 1e-9)
    return t.c + c0 * a, t.f - r1 * e, t.c + c1 * a, t.f - r0 * e


def build_mosaic(srcs, box=BOX):
    t0 = srcs[0].transform
    bounds = snap_outward(t0, box["west"] - BUFFER_DEG, box["south"] - BUFFER_DEG,
                          box["east"] + BUFFER_DEG, box["north"] + BUFFER_DEG)
    mosaic, mt = merge(srcs, bounds=bounds, res=(t0.a, -t0.e), nodata=np.nan,
                       dtype="float32", resampling=Resampling.nearest)
    return mosaic[0], mt


def inner_utm_rect(box, n=500):
    """Largest RES-aligned UTM rectangle that lies inside the lat/lon box.

    In UTM the box's edges are slightly tilted and curved, so sample each
    edge densely and take the tightest bound on each side.
    """
    lons = np.linspace(box["west"], box["east"], n)
    lats = np.linspace(box["south"], box["north"], n)
    _, y_s = to_utm(lons, np.full(n, box["south"]))
    _, y_n = to_utm(lons, np.full(n, box["north"]))
    x_w, _ = to_utm(np.full(n, box["west"]), lats)
    x_e, _ = to_utm(np.full(n, box["east"]), lats)
    left = math.ceil(x_w.max() / RES) * RES
    right = math.floor(x_e.min() / RES) * RES
    bottom = math.ceil(y_s.max() / RES) * RES
    top = math.floor(y_n.min() / RES) * RES
    return left, bottom, right, top


def reproject_to_utm(mosaic, mt, box=BOX):
    left, bottom, right, top = inner_utm_rect(box)
    width = int(round((right - left) / RES))
    height = int(round((top - bottom) / RES))
    dst_t = rasterio.transform.from_origin(left, top, RES, RES)
    dst = np.full((height, width), np.nan, dtype="float32")
    # tolerance=0: transform every pixel exactly instead of GDAL's default
    # approximation (up to 0.125 source pixel of error).
    reproject(mosaic, dst, src_transform=mt, src_crs=GEO_CRS, src_nodata=np.nan,
              dst_transform=dst_t, dst_crs=UTM_CRS, dst_nodata=np.nan,
              resampling=Resampling.bilinear, tolerance=0)
    return DEM(z=dst.astype(np.float64), transform=dst_t, crs=UTM_CRS)


# --------------------------------------------------------------- checks ----

class Checks:
    def __init__(self):
        self.failed = []

    def report(self, name, ok, detail):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            self.failed.append(name)


def check_mosaic_matches_tiles(checks, mosaic, mt, srcs):
    """Every mosaic pixel must be an exact copy of the raw tile pixel."""
    a, e = mt.a, -mt.e
    total, bad = 0, 0
    for s in srcs:
        st = s.transform
        # Offset of this tile's origin in mosaic pixels (integers by construction).
        col0 = round((st.c - mt.c) / a)
        row0 = round((mt.f - st.f) / e)
        r_lo, r_hi = max(row0, 0), min(row0 + s.height, mosaic.shape[0])
        c_lo, c_hi = max(col0, 0), min(col0 + s.width, mosaic.shape[1])
        if r_lo >= r_hi or c_lo >= c_hi:
            continue
        tile = s.read(1, window=((r_lo - row0, r_hi - row0), (c_lo - col0, c_hi - col0)))
        part = mosaic[r_lo:r_hi, c_lo:c_hi]
        total += part.size
        bad += int((part != tile).sum())
    checks.report("mosaic is an exact copy of the tiles", bad == 0 and total == mosaic.size,
                  f"{total:,} of {mosaic.size:,} pixels compared, {bad} differ")


def check_dem_matches_mosaic(checks, dem, mosaic, mt):
    """Compare every DEM pixel with an independent bilinear sample of the mosaic."""
    lons_c = mt.c + (np.arange(mosaic.shape[1]) + 0.5) * mt.a
    lats_c = mt.f + (np.arange(mosaic.shape[0]) + 0.5) * mt.e
    interp = RegularGridInterpolator((lats_c[::-1], lons_c), mosaic[::-1].astype(np.float64),
                                     bounds_error=True)
    X, Y = np.meshgrid(dem.x, dem.y)
    lon, lat = to_lonlat(X.ravel(), Y.ravel())
    ref = interp(np.c_[lat, lon]).reshape(dem.z.shape)
    diff = np.abs(dem.z - ref)
    lon = lon.reshape(dem.z.shape)
    lat = lat.reshape(dem.z.shape)

    # Seams: the tile boundaries at 28 N and 87 E (pixel edges, half a pixel off).
    seam_lat = round(lat.mean()) + mt.a / 2  # 28.000139
    seam_lon = round(lon.mean()) - mt.a / 2  # 86.999861
    band = 0.002
    near_seam = (np.abs(lat - seam_lat) < band) | (np.abs(lon - seam_lon) < band)
    quads = {
        "SW": (lat < seam_lat) & (lon < seam_lon), "SE": (lat < seam_lat) & (lon >= seam_lon),
        "NW": (lat >= seam_lat) & (lon < seam_lon), "NE": (lat >= seam_lat) & (lon >= seam_lon),
        "seams": near_seam,
    }
    parts = []
    ok = True
    for name, m in quads.items():
        if not m.any():
            continue
        mx = float(diff[m].max())
        ok &= mx <= SOURCE_MAX_ABS_M
        parts.append(f"{name} n={m.sum():,} median {np.median(diff[m]):.4f} max {mx:.4f}")
    checks.report(f"DEM matches bilinear source sample (max <= {SOURCE_MAX_ABS_M} m)", ok,
                  "; ".join(parts))


def check_grid(checks, dem, box=BOX):
    n_nan = int(np.isnan(dem.z).sum())
    checks.report("no missing pixels", n_nan == 0, f"{n_nan} missing")

    left, right, bottom, top = dem.extent
    lons, lats = to_lonlat([left, right, right, left], [bottom, bottom, top, top])
    inside = (lons.min() >= box["west"] and lons.max() <= box["east"]
              and lats.min() >= box["south"] and lats.max() <= box["north"])
    km_per_deg_lon = 111.32 * math.cos(math.radians((box["south"] + box["north"]) / 2))
    gaps_km = [(lats.min() - box["south"]) * 110.9, (box["north"] - lats.max()) * 110.9,
               (lons.min() - box["west"]) * km_per_deg_lon,
               (box["east"] - lons.max()) * km_per_deg_lon]
    checks.report("crop fits the box", inside and max(gaps_km) < BOX_MAX_GAP_KM,
                  f"corners {lats.min():.4f}-{lats.max():.4f} N, {lons.min():.4f}-{lons.max():.4f} E;"
                  f" largest gap {max(gaps_km):.2f} km")


def check_summit(checks, dem):
    r, c = np.unravel_index(np.nanargmax(dem.z), dem.z.shape)
    zmax = dem.z[r, c]
    glon, glat = to_lonlat(dem.x[c], dem.y[r])
    lat, lon, official = PEAKS["Everest"]
    ex, ey = to_utm(lon, lat)
    d = math.hypot(dem.x[c] - ex[0], dem.y[r] - ey[0])
    checks.report(f"highest pixel within {SUMMIT_MAX_OFFSET_M} m of Everest summit",
                  d <= SUMMIT_MAX_OFFSET_M,
                  f"{glat[0]:.5f} N, {glon[0]:.5f} E, {d:.0f} m away")
    deficit = official - zmax
    checks.report(f"highest pixel 0-{SUMMIT_MAX_DEFICIT_M} m below {official} m",
                  0 <= deficit <= SUMMIT_MAX_DEFICIT_M, f"{zmax:.1f} m ({-deficit:+.1f} m)")


def local_max(dem, lat, lon, radius_m=PEAK_SEARCH_M):
    """Highest pixel whose centre is within radius_m of (lat, lon).

    Returns (height, distance m, lat, lon), or None if no pixel qualifies.
    """
    px, py = (v[0] for v in to_utm(lon, lat))
    r0, c0 = dem.rowcol(px, py)
    rx, ry = dem.res
    kr, kc = math.ceil(radius_m / ry) + 1, math.ceil(radius_m / rx) + 1
    rs = slice(max(r0 - kr, 0), min(r0 + kr + 1, dem.z.shape[0]))
    cs = slice(max(c0 - kc, 0), min(c0 + kc + 1, dem.z.shape[1]))
    X, Y = np.meshgrid(dem.x[cs], dem.y[rs])
    dist = np.hypot(X - px, Y - py)
    win = np.where(dist <= radius_m, dem.z[rs, cs], -np.inf)
    if not np.isfinite(win).any():
        return None
    i, j = np.unravel_index(np.argmax(win), win.shape)
    mlon, mlat = to_lonlat(X[i, j], Y[i, j])
    return win[i, j], dist[i, j], mlat[0], mlon[0]


def print_reference_table(dem):
    print(f"\nhighest pixel within {PEAK_SEARCH_M} m of each named peak (for information):")
    print(f"  {'peak':8s} {'DEM':>6s} {'official':>8s} {'diff':>6s} {'offset':>7s}")
    for name, (lat, lon, h) in PEAKS.items():
        hit = local_max(dem, lat, lon)
        if hit is None:
            print(f"  {name:8s}  outside the grid")
            continue
        zmax, dist, _, _ = hit
        print(f"  {name:8s} {zmax:6.0f} {h:8d} {zmax - h:+6.0f} {dist:6.0f}m")
    bx, by = to_utm(BASE_CAMP[1], BASE_CAMP[0])
    br, bc = dem.rowcol(bx[0], by[0])
    print(f"  Base Camp pixel: {dem.z[br, bc]:.0f} m (published ~5,364 m; the camp moves)")
    print(f"  height range {np.nanmin(dem.z):.0f}-{np.nanmax(dem.z):.0f} m")


# -------------------------------------------------------------- outputs ----

def write_dem(dem, path=DEM_PATH, box=BOX):
    """Write to a temporary file, verify it reads back identically, then swap in."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.tif")
    h, w = dem.z.shape
    profile = dict(driver="GTiff", width=w, height=h, count=1, dtype="float32",
                   crs=UTM_CRS, transform=dem.transform, nodata=np.nan, compress="deflate",
                   predictor=3, tiled=True)
    data = dem.z.astype("float32")
    with rasterio.open(tmp, "w", **profile) as out:
        out.write(data, 1)
        out.update_tags(source="Copernicus GLO-30 DSM", vertical_datum="EGM2008",
                        resampling="bilinear",
                        box=f"{box['south']}-{box['north']}N {box['west']}-{box['east']}E")
    back = load_dem(tmp)
    if not (np.array_equal(back.z.astype("float32"), data) and back.transform == dem.transform):
        tmp.unlink()
        raise SystemExit("written DEM does not read back identically; previous file kept")
    os.replace(tmp, path)
    print(f"wrote {path.relative_to(path.parents[1])}: {h} x {w} px "
          f"({w * dem.res[0] / 1000:.1f} x {h * dem.res[1] / 1000:.1f} km)")


def label_points(ax):
    for name, (lat, lon, _) in PEAKS.items():
        x, y = to_utm(lon, lat)
        ax.plot(x / 1000, y / 1000, "^", ms=6, mfc="white", mec="black", mew=0.8)
        ax.annotate(name, (x[0] / 1000, y[0] / 1000), xytext=(5, 4),
                    textcoords="offset points", fontsize=8, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    x, y = to_utm(BASE_CAMP[1], BASE_CAMP[0])
    ax.plot(x / 1000, y / 1000, "o", ms=5, mfc="red", mec="black", mew=0.8)
    ax.annotate("Base Camp", (x[0] / 1000, y[0] / 1000), xytext=(5, -10),
                textcoords="offset points", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))


def style_axes(ax, title):
    ax.set_title(title)
    ax.set_xlabel("easting (km, UTM 45N)")
    ax.set_ylabel("northing (km, UTM 45N)")
    ax.set_aspect("equal")


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    out = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out.relative_to(FIG_DIR.parent)}")


def plot_hillshade(dem):
    dx, dy = dem.res
    lo, hi = np.nanmin(dem.z), np.nanmax(dem.z)
    ls = LightSource(azdeg=315, altdeg=45)
    rgb = ls.shade(dem.z, cmap=plt.get_cmap("gist_earth"), blend_mode="soft",
                   vert_exag=1, dx=dx, dy=dy, vmin=lo, vmax=hi)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(rgb, extent=[e / 1000 for e in dem.extent])
    sm = plt.cm.ScalarMappable(cmap="gist_earth", norm=plt.Normalize(lo, hi))
    fig.colorbar(sm, ax=ax, shrink=0.8, label="height (m, EGM2008)")
    label_points(ax)
    style_axes(ax, "Everest massif: Copernicus GLO-30 hillshade")
    save(fig, "phase1_hillshade.png")


def plot_contours(dem):
    dx, dy = dem.res
    shade = LightSource(azdeg=315, altdeg=45).hillshade(dem.z, vert_exag=1, dx=dx, dy=dy)
    xk, yk = dem.x / 1000, dem.y / 1000
    lo = math.ceil(np.nanmin(dem.z) / 100) * 100
    hi = np.nanmax(dem.z)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(shade, extent=[e / 1000 for e in dem.extent], cmap="gray", vmin=0, vmax=1,
              alpha=0.35)
    ax.contour(xk, yk, dem.z, levels=np.arange(lo, hi, 100), colors="saddlebrown",
               linewidths=0.25, alpha=0.6)
    major = ax.contour(xk, yk, dem.z, levels=np.arange(math.ceil(lo / 500) * 500, hi, 500),
                       colors="saddlebrown", linewidths=0.8)
    ax.clabel(major, fmt="%d", fontsize=6, inline=True)
    label_points(ax)
    style_axes(ax, "Everest massif: contours every 100 m (bold every 500 m)")
    save(fig, "phase1_contours.png")


# ----------------------------------------------------------------- main ----

def build_dem(box):
    """Tiles -> mosaic -> UTM DEM for `box`, with Phase 1's in-memory checks.

    Closes the tiles and prints the check lines. Returns (dem, checks).
    """
    srcs = open_tiles()
    try:
        mosaic, mt = build_mosaic(srcs, box)
        print(f"mosaic (lat/lon): {mosaic.shape[0]} x {mosaic.shape[1]} px")
        dem = reproject_to_utm(mosaic, mt, box)
        print(f"DEM (UTM 45N): {dem.z.shape[0]} x {dem.z.shape[1]} px\n")

        checks = Checks()
        check_mosaic_matches_tiles(checks, mosaic, mt, srcs)
    finally:
        for s in srcs:
            s.close()
    check_dem_matches_mosaic(checks, dem, mosaic, mt)
    check_grid(checks, dem, box)
    check_summit(checks, dem)
    return dem, checks


def main():
    dem, checks = build_dem(BOX)
    print_reference_table(dem)

    if checks.failed:
        print(f"\n{len(checks.failed)} check(s) failed; {DEM_PATH.name} and figures NOT written.")
        raise SystemExit(1)
    print("\nall checks passed\n")
    write_dem(dem)
    plot_hillshade(dem)
    plot_contours(dem)


if __name__ == "__main__":
    main()
