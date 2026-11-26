"""Phase 2: 3D render of the Everest massif from data/everest.tif.

    python phase2_3d.py           # interactive window with an exaggeration slider
    python phase2_3d.py --save    # off-screen screenshots into figures/

TerrainScene is reusable: later phases add gradient-ascent paths and routes
with add_path(), and they follow the surface when the exaggeration changes.

Coordinates are shifted so the grid's south-west corner is (0, 0). VTK
renders in float32, and raw UTM northings (~3.1 million m) would lose
sub-metre precision.
"""
import argparse
import math

import numpy as np
import pyvista as pv

from terrain import BASE_CAMP, FIG_DIR, PEAKS, load_dem, to_utm

CMAP = "gist_earth"  # same colour scale as the Phase 1 hillshade
EXAG_RANGE = (1.0, 5.0)
LIFT_M = 15.0          # draped lines sit this far above the surface (true metres)
LABEL_LIFT_M = 45.0    # labels sit this far above the surface
FRAME_FRACTION = 0.8   # keep the frame target within 80% of the half view angle
EDGE_TOL_M = 1e-6


def grid_indices(n, step):
    """Every step-th index from 0, always including the last one (n - 1)."""
    return np.unique(np.r_[np.arange(0, n, step), n - 1])


class DisplayedSurface:
    """The terrain exactly as drawn: grid nodes joined into triangles.

    x increases with column, y decreases with row, z[row, col]. Spacing may
    be uneven (the last row/column of a subsampled grid usually is).

    VTK splits each grid cell into two triangles, and the renderer picks the
    diagonal. upper() is the higher of the two possible triangulations, so
    anything drawn at or above it is never hidden by the surface, whichever
    diagonal is used.
    """

    def __init__(self, x, y, z):
        self.x, self.y, self.z = np.asarray(x), np.asarray(y), np.asarray(z)
        if len(self.x) < 2 or len(self.y) < 2:
            raise ValueError("surface needs at least 2 rows and 2 columns")
        self._neg_y = -self.y  # increasing, for searchsorted

    def require_inside(self, x, y):
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        out = ((x < self.x[0] - EDGE_TOL_M) | (x > self.x[-1] + EDGE_TOL_M)
               | (y > self.y[0] + EDGE_TOL_M) | (y < self.y[-1] - EDGE_TOL_M))
        if out.any():
            k = int(np.argmax(out))
            raise ValueError(
                f"{int(out.sum())} point(s) outside the terrain grid, e.g. local "
                f"({x[k]:.1f}, {y[k]:.1f}) m; grid spans x 0-{self.x[-1]:.0f}, "
                f"y {self.y[-1]:.0f}-{self.y[0]:.0f}")

    def _cell(self, x, y):
        """Cell (i, j) and in-cell coordinates u (east), v (south) in [0, 1]."""
        j = np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, len(self.x) - 2)
        i = np.clip(np.searchsorted(self._neg_y, -y, side="right") - 1, 0, len(self.y) - 2)
        u = (x - self.x[j]) / (self.x[j + 1] - self.x[j])
        v = (self.y[i] - y) / (self.y[i] - self.y[i + 1])
        return i, j, np.clip(u, 0, 1), np.clip(v, 0, 1)

    def _upper_in_cell(self, i, j, u, v):
        z = self.z
        z00, z10, z01, z11 = z[i, j], z[i, j + 1], z[i + 1, j], z[i + 1, j + 1]
        # Diagonal 00-11.
        a = np.where(u >= v, z00 + u * (z10 - z00) + v * (z11 - z10),
                     z00 + v * (z01 - z00) + u * (z11 - z01))
        # Diagonal 10-01.
        b = np.where(u + v <= 1, z00 + u * (z10 - z00) + v * (z01 - z00),
                     z11 + (1 - u) * (z01 - z11) + (1 - v) * (z10 - z11))
        return np.maximum(a, b)

    def upper(self, x, y):
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        self.require_inside(x, y)
        return self._upper_in_cell(*self._cell(x, y))

    def _segment_ts(self, xa, ya, xb, yb):
        """Parameters t in [0, 1] where segment A->B crosses a grid line or diagonal.

        Between consecutive t values the segment stays in one triangle of each
        triangulation, so upper() is the max of two linear functions there:
        convex, hence below the straight chord between its endpoint values.
        """
        ts = [np.array([0.0, 1.0])]
        dx, dy = xb - xa, yb - ya
        if dx:
            gx = self.x[(self.x > min(xa, xb)) & (self.x < max(xa, xb))]
            ts.append((gx - xa) / dx)
        if dy:
            gy = self.y[(self.y > min(ya, yb)) & (self.y < max(ya, yb))]
            ts.append((gy - ya) / dy)
        t = np.unique(np.concatenate(ts))

        # Diagonal crossings, piece by piece (each piece lies in one cell).
        ta, tb = t[:-1], t[1:]
        tm = (ta + tb) / 2
        i, j, _, _ = self._cell(xa + tm * dx, ya + tm * dy)

        def uv(tt):
            x, y = xa + tt * dx, ya + tt * dy
            return ((x - self.x[j]) / (self.x[j + 1] - self.x[j]),
                    (self.y[i] - y) / (self.y[i] - self.y[i + 1]))

        (ua, va), (ub, vb) = uv(ta), uv(tb)
        extra = []
        for fa, fb in ((ua - va, ub - vb), (ua + va - 1, ub + vb - 1)):
            cross = fa * fb < 0
            extra.append(ta[cross] + fa[cross] / (fa[cross] - fb[cross]) * (tb - ta)[cross])
        return np.unique(np.concatenate([t] + extra))

    def drape(self, x, y):
        """Densify a polyline so it never dips below upper(); returns (x, y, z)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        self.require_inside(x, y)
        if len(x) == 1:
            return x, y, self.upper(x, y)
        xs, ys = [x[:1]], [y[:1]]
        for k in range(len(x) - 1):
            xa, ya, xb, yb = x[k], y[k], x[k + 1], y[k + 1]
            if xa == xb and ya == yb:
                continue
            t = self._segment_ts(xa, ya, xb, yb)[1:]
            xs.append(xa + t * (xb - xa))
            ys.append(ya + t * (yb - ya))
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        return xs, ys, self.upper(xs, ys)


def check_step(step, shape):
    if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 1:
        raise ValueError(f"step must be a positive integer, got {step!r}")
    if step >= min(shape) - 1:
        raise ValueError(f"step {step} is too coarse for a {shape[0]} x {shape[1]} grid")
    return int(step)


def check_exag(value, rng=None):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"exaggeration must be a number, got {value!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"exaggeration must be finite and positive, got {value}")
    if rng and not rng[0] <= value <= rng[1]:
        raise ValueError(f"exaggeration must be between {rng[0]:g} and {rng[1]:g}, got {value:g}")
    return value


class TerrainScene:
    def __init__(self, dem, exag=1.0, step=1, off_screen=False, window_size=(1600, 1000)):
        step = check_step(step, dem.z.shape)
        self.exag = check_exag(exag)
        self.dem = dem
        self.origin = np.array([dem.x[0], dem.y[-1]])
        self._lifted = []  # (mesh, true heights) pairs rescaled by set_exag
        self._frame_xy = None
        self._user_dist = self._auto_dist = None

        # The displayed grid, shared by the mesh and every overlay.
        rows, cols = grid_indices(dem.z.shape[0], step), grid_indices(dem.z.shape[1], step)
        gx, gy = dem.x[cols] - self.origin[0], dem.y[rows] - self.origin[1]
        gz = dem.z[np.ix_(rows, cols)]
        self.terrain = DisplayedSurface(gx, gy, gz)

        X, Y = np.meshgrid(gx, gy)
        self.surface = pv.StructuredGrid(X, Y, gz * self.exag)
        self.surface["height (m)"] = gz.ravel(order="F")  # StructuredGrid uses F order
        self._lifted.append((self.surface, gz.ravel(order="F").copy()))

        pv.global_theme.font.color = "black"
        self.plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)
        self.plotter.set_background("white", top="#cfe3f5")
        # Round colour limits so the colour bar ticks land on whole kilometres.
        clim = (np.floor(np.nanmin(gz) / 1000) * 1000, np.ceil(np.nanmax(gz) / 1000) * 1000)
        self.plotter.add_mesh(
            self.surface, scalars="height (m)", cmap=CMAP, clim=clim, smooth_shading=True,
            specular=0.0, ambient=0.15,
            # Units go in the tick labels: VTK draws a horizontal bar's title on
            # top of its labels. Heights are metres above the EGM2008 geoid.
            scalar_bar_args=dict(title=" ", vertical=False,
                                 position_x=0.62, position_y=0.04, width=0.34, height=0.07,
                                 n_labels=int((clim[1] - clim[0]) / 1000) + 1, fmt="%.0f m",
                                 label_font_size=14))
        self.plotter.scalar_bar.SetTextPositionToPrecedeScalarBar()  # labels under the bar
        self.plotter.add_axes(xlabel="E", ylabel="N", zlabel="Up")

    # -- geometry helpers ---------------------------------------------------

    def local(self, x_utm, y_utm):
        return (np.atleast_1d(np.asarray(x_utm, float)) - self.origin[0],
                np.atleast_1d(np.asarray(y_utm, float)) - self.origin[1])

    def _register(self, mesh, true_z):
        self._lifted.append((mesh, np.asarray(true_z, dtype=float)))
        pts = mesh.points.copy()
        pts[:, 2] = true_z * self.exag
        mesh.points = pts
        return mesh

    # -- things to draw -----------------------------------------------------

    def add_path(self, x_utm, y_utm, z=None, color="red", width=4, label=None):
        """Polyline through UTM points.

        z=None: drape it over the displayed surface. Each segment is split at
        every grid line and cell diagonal it crosses and lifted LIFT_M above
        the higher triangulation, so no ridge between vertices can hide it.

        z given: a 3D trajectory in true metres, drawn exactly as supplied
        (scaled only by the exaggeration).

        Points outside the grid raise ValueError.
        """
        lx, ly = self.local(x_utm, y_utm)
        if z is None:
            lx, ly, true_z = self.terrain.drape(lx, ly)
            true_z = true_z + LIFT_M
        else:
            self.terrain.require_inside(lx, ly)
            true_z = np.atleast_1d(np.asarray(z, float))
            if true_z.shape != lx.shape:
                raise ValueError(f"z has {true_z.size} values for {lx.size} points")
        line = pv.lines_from_points(np.c_[lx, ly, true_z])
        self._register(line, true_z)
        self.plotter.add_mesh(line, color=color, line_width=width,
                              render_lines_as_tubes=True, label=label)
        return line

    def add_points(self, names, lats, lons, marker_color="white", font_size=16):
        lx, ly = self.local(*to_utm(np.asarray(lons), np.asarray(lats)))
        true_z = self.terrain.upper(lx, ly) + LABEL_LIFT_M
        pts = pv.PolyData(np.c_[lx, ly, true_z])
        pts["name"] = list(names)
        self._register(pts, true_z)
        self.plotter.add_point_labels(
            pts, "name", font_size=font_size, point_color=marker_color, point_size=10,
            render_points_as_spheres=True, shape_opacity=0.6, always_visible=True)
        return pts

    def add_landmarks(self):
        names = list(PEAKS)
        self.add_points(names, [PEAKS[n][0] for n in names], [PEAKS[n][1] for n in names])
        self.add_points(["Base Camp"], [BASE_CAMP[0]], [BASE_CAMP[1]], marker_color="red")

    # -- exaggeration and camera ------------------------------------------

    def frame_target(self):
        """Displayed 3D position of the point the camera keeps in frame."""
        tx, ty = self._frame_xy
        return np.array([tx, ty, self.terrain.upper(tx, ty)[0] * self.exag])

    def _fits(self, focal, direction, dist):
        w = self.frame_target() - (focal - direction * dist)
        c = w @ direction / np.linalg.norm(w)
        half = math.radians(self.plotter.camera.view_angle) / 2 * FRAME_FRACTION
        return c > 0 and math.acos(min(c, 1.0)) <= half

    def _fit_distance(self, focal, direction, dist):
        """Smallest distance >= dist that keeps the frame target in view."""
        if self._frame_xy is None or self._fits(focal, direction, dist):
            return dist
        lo, hi = dist, dist * 2
        while not self._fits(focal, direction, hi):
            lo, hi = hi, hi * 2
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if self._fits(focal, direction, mid) else (mid, hi)
        return hi

    def _place_camera(self, focal, direction, dist):
        cam = self.plotter.camera
        cam.focal_point = tuple(focal)
        cam.position = tuple(focal - direction * dist)
        cam.OrthogonalizeViewUp()
        self._auto_dist = dist
        self.plotter.reset_camera_clipping_range()

    def set_exag(self, value):
        """Rescale heights; keep the viewing direction and zoom, and the target in frame.

        The focal point rises with the terrain. The camera backs off only as
        far as needed to keep the frame target in view, and returns to the
        viewer's own distance when the exaggeration comes back down. A zoom
        made by the viewer becomes the new preferred distance.
        """
        value = check_exag(value)
        cam = self.plotter.camera
        pos, focal = np.array(cam.position), np.array(cam.focal_point)
        dist = float(np.linalg.norm(focal - pos))
        direction = (focal - pos) / dist
        if self._auto_dist is None or not math.isclose(dist, self._auto_dist, rel_tol=1e-6):
            self._user_dist = dist  # the viewer zoomed (or this is the first call)

        focal[2] *= value / self.exag
        self.exag = value
        for mesh, true_z in self._lifted:
            pts = mesh.points.copy()
            pts[:, 2] = true_z * self.exag
            mesh.points = pts
        self._place_camera(focal, direction, self._fit_distance(focal, direction, self._user_dist))
        self.plotter.render()

    def add_exag_slider(self):
        self.plotter.add_slider_widget(
            self.set_exag, rng=EXAG_RANGE, value=self.exag, title="vertical exaggeration",
            pointa=(0.03, 0.08), pointb=(0.30, 0.08), style="modern", fmt="%.1fx")

    def view_from(self, azimuth_deg, elevation_deg=28, distance_m=30_000, target=None):
        """Look at `target` (lat, lon; default Everest) from a compass bearing.

        The target also becomes the point kept in frame when the exaggeration
        changes.
        """
        lat, lon = target or PEAKS["Everest"][:2]
        fx, fy = (v[0] for v in self.local(*to_utm(lon, lat)))
        self._frame_xy = (fx, fy)
        focal = np.array([fx, fy, self.terrain.upper(fx, fy)[0] * self.exag * 0.75])
        az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
        # Bearing is where the camera stands, measured clockwise from north.
        direction = -np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az),
                               math.sin(el)])
        self.plotter.camera.view_up = (0, 0, 1)
        self._user_dist = distance_m
        self._place_camera(focal, direction, self._fit_distance(focal, direction, distance_m))

    def screenshot(self, path):
        self.plotter.screenshot(str(path))
        print(f"wrote {path.relative_to(FIG_DIR.parent)}")


def _positive_int(text):
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if v < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {v}")
    return v


def _exag_arg(text):
    try:
        return check_exag(text, EXAG_RANGE)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--save", action="store_true", help="write screenshots and exit")
    ap.add_argument("--exag", type=_exag_arg, default=1.5,
                    help=f"starting vertical exaggeration, {EXAG_RANGE[0]:g}-{EXAG_RANGE[1]:g}")
    ap.add_argument("--step", type=_positive_int, default=1,
                    help="use every n-th pixel (faster); the last row and column are kept")
    args = ap.parse_args()

    dem = load_dem()
    try:
        check_step(args.step, dem.z.shape)
    except ValueError as e:
        ap.error(str(e))

    if args.save:
        FIG_DIR.mkdir(exist_ok=True)
        scene = TerrainScene(dem, exag=1.0, step=args.step, off_screen=True,
                             window_size=(1920, 1200))
        scene.add_landmarks()
        shots = [  # (exaggeration, camera bearing, compass label)
            (1.0, 225, "SW"),
            (2.0, 225, "SW"),
            (1.5, 0, "N"),
        ]
        for exag, az, where in shots:
            scene.set_exag(exag)
            scene.view_from(az)
            scene.plotter.add_text(f"Everest massif, Copernicus GLO-30 · vertical exaggeration "
                                   f"{exag:g}x · view from the {where}",
                                   font_size=12, name="caption")
            scene.screenshot(FIG_DIR / f"phase2_3d_{where.lower()}_{exag:g}x.png")
        scene.plotter.close()
        return

    scene = TerrainScene(dem, exag=args.exag, step=args.step)
    scene.add_landmarks()
    scene.view_from(225)
    scene.add_exag_slider()
    scene.plotter.add_text("drag: rotate · shift+drag: pan · scroll: zoom · r: reset · q: quit",
                           font_size=10, position="upper_left")
    scene.plotter.show(title="Everest massif 3D")


if __name__ == "__main__":
    main()
