"""Time to a target from every pixel: one backward Dijkstra over the implicit grid graph.

The graph is Phase 3's (route_search): an edge p -> p + (dr, dc) for every
offset of neighbourhood(n_dirs) whose end lies on the grid, timed with
Tobler's function on the signed grade in the direction of travel. Instead of
building every edge up front (edge_times_h), the search runs from the target
backwards: finalising pixel u relaxes each predecessor p = u - (dr, dc) with
the cost t(p -> u), computed on the spot with exactly edge_times_h's
arithmetic (k = ceil(length / sample_m) sub-steps, bilinear heights in index
space as map_coordinates(order=1, mode="nearest"), sum of dd / v(dz / dd)).
Each edge is timed at most once, when its end u is finalised, so memory is a
few arrays of the grid's size.

Ties are broken deterministically: the heap is ordered by (hours, flat index)
and a relaxation needs a strictly lower time.

The compiled functions use numba's on-disk cache. Every compiled function and
every constant they read lives in this file, so numba's cache key (this
file's modification time and size) changes with any edit that can change the
result.
"""
import math
from dataclasses import dataclass

import numba
import numpy as np

from route_search import neighbourhood


@dataclass
class TimeField:
    hours: np.ndarray        # float64 (h, w): time from each pixel to the target; inf if unreachable
    next_idx: np.ndarray     # int32 (h, w): flat row-major index of the next pixel; -1 at target / unreachable
    target_rc: tuple[int, int]
    n_dirs: int
    res_m: float


@numba.njit(cache=True)
def _bilinear(z, rf, cf):
    """map_coordinates(z, [[rf], [cf]], order=1, mode="nearest") for a point inside the grid."""
    h, w = z.shape
    r0 = int(math.floor(rf))
    c0 = int(math.floor(cf))
    r1 = min(r0 + 1, h - 1)
    c1 = min(c0 + 1, w - 1)
    wr0 = 1.0 - (rf - r0)
    wr1 = 1.0 - wr0            # scipy's spline weights: the last one is 1 minus the others
    wc0 = 1.0 - (cf - c0)
    wc1 = 1.0 - wc0
    v = 0.0                    # scipy's order: footprint row-major, each term z * w_row * w_col
    v += z[r0, c0] * wr0 * wc0
    v += z[r0, c1] * wr0 * wc1
    v += z[r1, c0] * wr1 * wc0
    v += z[r1, c1] * wr1 * wc1
    return v


@numba.njit(cache=True)
def _edge_time_h(z, r, c, dr, dc, k, dd):
    """Hours for the edge (r, c) -> (r + dr, c + dc), as route_search.edge_times_h computes it."""
    rr = float(r)
    cc = float(c)
    z_prev = z[r, c]
    t = 0.0
    for j in range(1, k + 1):
        f = j / k
        z_j = _bilinear(z, rr + f * dr, cc + f * dc)
        t += dd / (1000.0 * (6.0 * math.exp(-3.5 * abs((z_j - z_prev) / dd + 0.05))))
        z_prev = z_j
    return t


@numba.njit(cache=True)
def _heap_less(ka, ia, kb, ib):
    return ka < kb or (ka == kb and ia < ib)


@numba.njit(cache=True)
def _backward_dijkstra(z, target, odr, odc, ok, odd):
    h, w = z.shape
    n = h * w
    dist = np.full(n, np.inf)
    nxt = np.full(n, -1, dtype=np.int32)
    done = np.zeros(n, dtype=np.bool_)

    cap = max(16, 2 * n)
    hk = np.empty(cap, dtype=np.float64)       # heap keys (hours), ties by hi (flat index)
    hi = np.empty(cap, dtype=np.int64)
    size = 0

    dist[target] = 0.0
    hk[0] = 0.0
    hi[0] = target
    size = 1
    n_off = odr.shape[0]

    while size > 0:
        d = hk[0]                               # pop the minimum (hours, index)
        u = hi[0]
        size -= 1
        if size > 0:
            kx = hk[size]
            ix = hi[size]
            pos = 0
            while True:
                ch = 2 * pos + 1
                if ch >= size:
                    break
                if ch + 1 < size and _heap_less(hk[ch + 1], hi[ch + 1], hk[ch], hi[ch]):
                    ch += 1
                if _heap_less(hk[ch], hi[ch], kx, ix):
                    hk[pos] = hk[ch]
                    hi[pos] = hi[ch]
                    pos = ch
                else:
                    break
            hk[pos] = kx
            hi[pos] = ix

        if done[u]:                             # lazy deletion: a stale entry
            continue
        done[u] = True
        ur = u // w
        uc = u - ur * w
        for o in range(n_off):
            pr = ur - odr[o]
            pc = uc - odc[o]
            if pr < 0 or pr >= h or pc < 0 or pc >= w:
                continue
            p = pr * w + pc
            if done[p]:                         # already final: dist[p] <= d < d + t(p -> u)
                continue
            cand = d + _edge_time_h(z, pr, pc, odr[o], odc[o], ok[o], odd[o])
            if cand < dist[p]:
                dist[p] = cand
                nxt[p] = u
                if size == cap:                 # grow the heap
                    cap *= 2
                    nk = np.empty(cap, dtype=np.float64)
                    ni = np.empty(cap, dtype=np.int64)
                    nk[:size] = hk[:size]
                    ni[:size] = hi[:size]
                    hk = nk
                    hi = ni
                pos = size                      # push (cand, p)
                size += 1
                while pos > 0:
                    par = (pos - 1) // 2
                    if _heap_less(cand, p, hk[par], hi[par]):
                        hk[pos] = hk[par]
                        hi[pos] = hi[par]
                        pos = par
                    else:
                        break
                hk[pos] = cand
                hi[pos] = p
    return dist, nxt


def time_to_target(z: np.ndarray, res_m: float, target_rc, n_dirs: int,
                   sample_m: float = 5.0) -> TimeField:
    """Fastest walking time (h) from every pixel of z to target_rc, on n_dirs headings."""
    z = np.ascontiguousarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"z must be 2-D, got shape {z.shape}")
    h, w = z.shape
    if h * w >= 2 ** 31:
        raise ValueError(f"grid too large for int32 indices: {h} x {w}")
    res_m = float(res_m)
    if not (math.isfinite(res_m) and res_m > 0):
        raise ValueError(f"square pixels with res_m > 0 required, got res_m={res_m}")
    if not (math.isfinite(sample_m) and sample_m > 0):
        raise ValueError(f"sample_m must be > 0, got {sample_m}")
    tr, tc = (int(v) for v in target_rc)
    if not (0 <= tr < h and 0 <= tc < w):
        raise ValueError(f"target pixel {(tr, tc)} is outside the grid ({h} x {w})")

    offsets = neighbourhood(n_dirs)
    # Per-offset sub-step count and length, with edge_times_h's exact Python expressions.
    ks, dds = [], []
    for dr, dc in offsets:
        length = res_m * math.hypot(dr, dc)
        k = math.ceil(length / sample_m)
        ks.append(k)
        dds.append(length / k)
    dist, nxt = _backward_dijkstra(z, tr * w + tc,
                                   np.ascontiguousarray(offsets[:, 0], dtype=np.int64),
                                   np.ascontiguousarray(offsets[:, 1], dtype=np.int64),
                                   np.array(ks, dtype=np.int64), np.array(dds, dtype=np.float64))
    return TimeField(dist.reshape(h, w), nxt.reshape(h, w), (tr, tc), int(n_dirs), res_m)


def route_rc(field: TimeField, start_rc) -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns of the fastest route from start_rc to the target, both inclusive."""
    h, w = field.hours.shape
    r, c = (int(v) for v in start_rc)
    if not (0 <= r < h and 0 <= c < w):
        raise ValueError(f"start pixel {(r, c)} is outside the grid ({h} x {w})")
    if not np.isfinite(field.hours[r, c]):
        raise ValueError(f"start pixel {(r, c)} cannot reach the target {field.target_rc}")
    nxt = field.next_idx.ravel()
    path = [r * w + c]
    for _ in range(h * w):
        p = int(nxt[path[-1]])
        if p < 0:
            break
        path.append(p)
    else:
        raise RuntimeError(f"next_idx has a cycle on the route from {(r, c)}")
    path = np.array(path, dtype=np.int64)
    rows, cols = path // w, path % w
    if (int(rows[-1]), int(cols[-1])) != tuple(field.target_rc):
        raise RuntimeError(f"the route from {(r, c)} ends at {(int(rows[-1]), int(cols[-1]))}, "
                           f"not at the target {field.target_rc}")
    return rows, cols
