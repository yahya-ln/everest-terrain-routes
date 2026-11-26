"""Fastest walking route on the DEM: Dijkstra over a directed pixel graph.

Every pixel in a search window around start and end is a node. Each node
has an edge to the pixel at each of n_dirs headings (8 = approach B, 16-64 =
approach C). An edge is timed with Tobler's hiking function on the signed
grade in its direction of travel, sampled at <= sample_m horizontal steps
along the straight edge, so the uphill and downhill edges between the same
two pixels have different times.

The route is a polyline through pixel centres, ordered start -> end. If it
touches a window border that is not also the grid border, the window was
too small and `Route.window_edge_hit` is set.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from terrain import DEM

N_DIRS = (8, 16, 32, 48, 64)


def tobler_kmh(s):
    """Walking speed (km/h) on signed grade s = dz/dd in the direction of travel."""
    return 6.0 * np.exp(-3.5 * np.abs(s + 0.05))


@dataclass
class Route:
    name: str
    x: np.ndarray                      # UTM eastings of the vertices, start -> end
    y: np.ndarray                      # UTM northings
    search_cost_h: float | None = None
    window_edge_hit: bool = False
    note: str = ""


def neighbourhood(n_dirs: int) -> np.ndarray:
    """The n_dirs shortest primitive (dr, dc) steps, ordered by length, then angle."""
    if n_dirs not in N_DIRS:
        raise ValueError(f"n_dirs must be one of {N_DIRS}, got {n_dirs}")
    # All primitive vectors up to length sqrt(29) have |dr|, |dc| <= 5, and the
    # 64 shortest end exactly at a complete length group (see N_DIRS).
    cand = [(dr, dc) for dr in range(-5, 6) for dc in range(-5, 6)
            if (dr, dc) != (0, 0) and math.gcd(abs(dr), abs(dc)) == 1]
    cand.sort(key=lambda v: (v[0] ** 2 + v[1] ** 2, math.atan2(v[0], v[1])))
    return np.array(cand[:n_dirs], dtype=int)


def search_window(shape: tuple[int, int], start_rc, end_rc, margin_px: int) -> tuple[int, int, int, int]:
    """(r0, r1, c0, c1), half-open: the endpoints' bounding box grown by margin_px, clipped to the grid."""
    h, w = shape
    (sr, sc), (er, ec) = start_rc, end_rc
    return (max(0, min(sr, er) - margin_px), min(h, max(sr, er) + margin_px + 1),
            max(0, min(sc, ec) - margin_px), min(w, max(sc, ec) + margin_px + 1))


def edge_times_h(z: np.ndarray, res_m: float, offsets: np.ndarray,
                 sample_m: float = 5.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directed edges p -> p + (dr, dc) for every offset whose end lies inside z.

    Returns (src, dst, hours) over flattened (row-major) indices of z. Each
    edge is split into k = ceil(length / sample_m) equal sub-steps; heights at
    the sub-step points are bilinear (map_coordinates, order=1, index space),
    and the edge time is the sum of dd / v(dz / dd).
    """
    h, w = z.shape
    idx = np.arange(h * w, dtype=np.int32 if h * w < 2 ** 31 else np.int64).reshape(h, w)
    srcs, dsts, hours = [], [], []
    for dr, dc in np.asarray(offsets, dtype=int):
        rs = slice(max(0, -dr), h - max(0, dr))      # sources whose end stays on the grid
        cs = slice(max(0, -dc), w - max(0, dc))
        if rs.start >= rs.stop or cs.start >= cs.stop:
            continue
        rr, cc = (a.ravel().astype(float) for a in np.mgrid[rs, cs])
        length = res_m * math.hypot(dr, dc)
        k = math.ceil(length / sample_m)
        dd = length / k
        z_prev = z[rs, cs].ravel()
        t = np.zeros(len(rr))
        for j in range(1, k + 1):
            f = j / k
            z_j = map_coordinates(z, [rr + f * dr, cc + f * dc], order=1, mode="nearest")
            t += dd / (1000.0 * tobler_kmh((z_j - z_prev) / dd))
            z_prev = z_j
        srcs.append(idx[rs, cs].ravel())
        dsts.append(idx[rs.start + dr:rs.stop + dr, cs.start + dc:cs.stop + dc].ravel())
        hours.append(t)
    return np.concatenate(srcs), np.concatenate(dsts), np.concatenate(hours)


def fastest_route(dem: DEM, start_rc: tuple[int, int], end_rc: tuple[int, int], n_dirs: int,
                  margin_m: float = 5000.0, sample_m: float = 5.0, name: str | None = None) -> Route:
    """Fastest start -> end route under directed Tobler time, searched on n_dirs headings."""
    h, w = dem.z.shape
    start_rc, end_rc = tuple(int(v) for v in start_rc), tuple(int(v) for v in end_rc)
    for label, (r, c) in (("start", start_rc), ("end", end_rc)):
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError(f"{label} pixel {(r, c)} is outside the grid ({h} x {w})")
    if start_rc == end_rc:
        raise ValueError("start and end are the same pixel")
    xres, yres = dem.res
    if xres != yres:
        raise ValueError(f"square pixels required, got {xres} x {yres} m")
    offsets = neighbourhood(n_dirs)

    r0, r1, c0, c1 = search_window((h, w), start_rc, end_rc, math.ceil(margin_m / xres))
    zw = dem.z[r0:r1, c0:c1]
    ww = c1 - c0
    src, dst, hours = edge_times_h(zw, xres, offsets, sample_m)
    graph = coo_matrix((hours, (src, dst)), shape=(zw.size, zw.size)).tocsr()
    del src, dst, hours

    s = (start_rc[0] - r0) * ww + (start_rc[1] - c0)
    e = (end_rc[0] - r0) * ww + (end_rc[1] - c0)
    dist, pred = dijkstra(graph, directed=True, indices=s, return_predecessors=True)
    if not np.isfinite(dist[e]):
        raise ValueError("end is unreachable from start inside the search window")

    path = [e]
    while path[-1] != s:
        path.append(pred[path[-1]])
    path = np.array(path[::-1])
    rows, cols = path // ww + r0, path % ww + c0

    edge_hit = bool((r0 > 0 and (rows == r0).any()) or (r1 < h and (rows == r1 - 1).any())
                    or (c0 > 0 and (cols == c0).any()) or (c1 < w and (cols == c1 - 1).any()))
    if name is None:
        name = "B8" if n_dirs == 8 else f"C{n_dirs}"
    return Route(name, dem.x[cols], dem.y[rows], float(dist[e]), edge_hit)
