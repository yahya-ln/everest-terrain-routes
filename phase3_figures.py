"""Phase 3 figures: the routes on a hillshade map, draped on the 3D surface,
and as an elevation profile with cumulative walking time.

The map follows the Phase 1 hillshade style (LightSource 315/45, gist_earth,
km axes, 200 dpi). The 3D view uses phase2_3d.TerrainScene, whose add_path
drapes each route over the displayed surface so no segment can pass through
it. The profile's cumulative time is the independent judge's, from one
sampling pass per route (route_judge.judge_profile), so its last value is the
route's judged time.
"""
from itertools import cycle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from phase2_3d import TerrainScene
from real_route import real_route
from route_compare import densify
from route_judge import judge_profile
from terrain import FIG_DIR, to_utm

WINNER_COLOR = "red"
REAL_COLOR = "#1f4fd1"
OTHER_COLOR = "0.25"
OTHER_DASHES = [(0, (6, 3)), (0, (2, 2)), (0, (8, 2, 2, 2)), (0, (4, 1.5)), (0, (10, 3, 2, 3, 2, 3))]
MAP_MARGIN_M = 1500.0   # map frame around all routes
VIEW_ELEVATION_DEG = 50  # 3D camera height above the horizon
DPI = 200               # as Phase 1
MAP_LABELS = {"Base Camp": "Base Camp (sampling site)",
              "Camp 3": "Camp 3 (elevation agreement only)"}


def dem_heights(dem, x, y):
    """Bilinear DEM heights at UTM points (NaN off the grid)."""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if x.size == 0:
        return np.empty(0)
    f = RegularGridInterpolator((dem.y[::-1], dem.x), dem.z[::-1], method="linear",
                                bounds_error=False, fill_value=np.nan)
    return f(np.column_stack([y, x]))


def cumulative_hours(dem, route):
    """Judged hours from the start to each vertex (one judge sampling pass)."""
    return judge_profile(dem, route.x, route.y)


def _along(x, y):
    """Cumulative horizontal distance (m) at each point of a polyline."""
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])


def _save(fig, path):
    path.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {path.relative_to(FIG_DIR.parent)}")


def _label(ax, text, xy_km, offset=(5, 4), **kw):
    ax.annotate(text, xy_km, xytext=offset, textcoords="offset points", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75), **kw)


def plot_routes_map(dem, routes, winner, waypoints, path):
    """Hillshade with every route: winner thick red, the mapped South Col route
    thick blue with its reference markers, the other methods thin grey dashed
    and labelled."""
    real = real_route(waypoints)
    win = routes[winner]
    others = [r for n, r in routes.items() if n not in (winner, real.name)]

    # Frame: all routes plus a margin, cut from the DEM (pixel edges for imshow).
    xs = np.concatenate([r.x for r in [win, real, *others]])
    ys = np.concatenate([r.y for r in [win, real, *others]])
    cols = np.nonzero((dem.x >= xs.min() - MAP_MARGIN_M) & (dem.x <= xs.max() + MAP_MARGIN_M))[0]
    rows = np.nonzero((dem.y >= ys.min() - MAP_MARGIN_M) & (dem.y <= ys.max() + MAP_MARGIN_M))[0]
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    z = dem.z[r0:r1, c0:c1]
    dx, dy = dem.res
    extent = [(dem.x[c0] - dx / 2) / 1000, (dem.x[c1 - 1] + dx / 2) / 1000,
              (dem.y[r1 - 1] - dy / 2) / 1000, (dem.y[r0] + dy / 2) / 1000]

    lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
    rgb = LightSource(azdeg=315, altdeg=45).shade(
        z, cmap=plt.get_cmap("gist_earth"), blend_mode="soft", vert_exag=1, dx=dx, dy=dy,
        vmin=lo, vmax=hi)
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.imshow(rgb, extent=extent)
    sm = plt.cm.ScalarMappable(cmap="gist_earth", norm=plt.Normalize(lo, hi))
    fig.colorbar(sm, ax=ax, shrink=0.8, label="height (m, EGM2008)")

    tree = cKDTree(np.column_stack(densify(win.x, win.y)[:2]))
    for r, dash in zip(others, cycle(OTHER_DASHES)):
        ax.plot(r.x / 1000, r.y / 1000, color=OTHER_COLOR, lw=1.1, ls=dash, label=r.name, zorder=2)
        k = int(np.argmax(tree.query(np.column_stack([r.x, r.y]))[0]))  # where it differs most
        _label(ax, r.name, (r.x[k] / 1000, r.y[k] / 1000), color="0.15")
    ax.plot(real.x / 1000, real.y / 1000, color=REAL_COLOR, lw=3.2, label="mapped South Col route (OSM)",
            zorder=3)
    ax.plot(win.x / 1000, win.y / 1000, color=WINNER_COLOR, lw=2.4,
            label=f"fastest route ({winner})", zorder=4)

    camps = [w for w in waypoints if w.published_alt_m is not None]
    cx, cy = to_utm(np.array([w.lon for w in camps]), np.array([w.lat for w in camps]))
    ax.plot(cx / 1000, cy / 1000, "o", ms=6, mfc="white", mec=REAL_COLOR, mew=1.6, zorder=5,
            label="reference markers (camps, landmarks)")
    for w, x, y in zip(camps, cx, cy):
        _label(ax, MAP_LABELS.get(w.name, w.name), (x / 1000, y / 1000), offset=(6, -11),
               color=REAL_COLOR)
    ax.plot(win.x[0] / 1000, win.y[0] / 1000, "s", ms=7, mfc="red", mec="black", zorder=6,
            label="search start (Base Camp pixel)")
    ax.plot(win.x[-1] / 1000, win.y[-1] / 1000, "^", ms=9, mfc="red", mec="black", zorder=6,
            label="search end (highest DEM pixel)")

    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.85)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_title(f"Fastest route ({winner}) vs the mapped South Col route")
    ax.set_xlabel("easting (km, UTM 45N)")
    ax.set_ylabel("northing (km, UTM 45N)")
    ax.set_aspect("equal")
    _save(fig, path)


def plot_routes_3d(dem, winner_route, real, path, camps=()):
    """Winner (red) and mapped South Col route (blue) draped on the 3D surface, seen from
    the south-west. `camps`: optional (name, lat, lon) markers."""
    scene = TerrainScene(dem, exag=1.5, off_screen=True, window_size=(1920, 1200))
    scene.add_landmarks()
    scene.add_path(real.x, real.y, color=REAL_COLOR, width=5)
    scene.add_path(winner_route.x, winner_route.y, color=WINNER_COLOR, width=5)
    if camps:
        names, lats, lons = zip(*camps)
        scene.add_points(names, lats, lons, marker_color=REAL_COLOR, font_size=13)
    # From 28° (the default) Nuptse's ridge hides the Western Cwm, and with it
    # the mapped route from Camp 1 to Camp 3; from 50° both routes show end to end.
    scene.view_from(225, elevation_deg=VIEW_ELEVATION_DEG)
    h = scene.plotter.window_size[1]
    scene.plotter.add_text("Fastest route vs the mapped South Col route · vertical exaggeration "
                           f"1.5x · view from the SW, {VIEW_ELEVATION_DEG}° above the horizon",
                           font_size=12, name="caption")
    scene.plotter.add_text(f"red: fastest route ({winner_route.name})", position=(10, h - 75),
                           font_size=12, color=WINNER_COLOR, name="key_winner")
    scene.plotter.add_text("blue: mapped South Col route (OSM)", position=(10, h - 110),
                           font_size=12, color=REAL_COLOR, name="key_real")
    try:
        scene.screenshot(path)
    finally:
        scene.plotter.close()


def plot_profile(dem, winner_route, real, path):
    """Height against horizontal distance for both routes, with the judged
    cumulative time on a second axis."""
    fig, ax = plt.subplots(figsize=(11, 6))
    ax2 = ax.twinx()
    handles = []
    for r, color, label in ((winner_route, WINNER_COLOR, f"fastest route ({winner_route.name})"),
                            (real, REAL_COLOR, "mapped South Col route")):
        px, py, _ = densify(r.x, r.y, 10.0)
        handles += ax.plot(_along(px, py) / 1000, dem_heights(dem, px, py), color=color, lw=1.8,
                           label=f"{label}: height")
        hours = cumulative_hours(dem, r)
        handles += ax2.plot(_along(r.x, r.y) / 1000, hours, color=color, lw=1.3, ls="--",
                            label=f"{label}: cumulative time ({hours[-1]:.2f} h)")
    ax.set_xlabel("horizontal distance from the route's start (km)")
    ax.set_ylabel("height (m, EGM2008)")
    ax2.set_ylabel("cumulative judged walking time (h)")
    ax2.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.85)
    ax.set_title("Elevation profile and walking time: fastest vs mapped South Col route")
    _save(fig, path)
