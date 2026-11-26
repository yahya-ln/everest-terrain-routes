"""Phase 4 figures: the hours-to-summit map and the arrival-sides (corridor) map.

Both take the wide DEM, the dict phase4_map.run returns, and the output path, and
follow the Phase 1-3 map style: LightSource(315, 45) soft hillshade, km axes in
UTM 45N, 200 dpi. The data layer (hours, or the corridor colours) is shaded by
the terrain with that light source, so relief stays readable under it.

- plot_hours_to_summit: hours to the summit pixel as a one-hue sequential scale
  (light = near the summit) whose top is the 99th percentile of the reachable
  pixels' hours, so the few far corners do not flatten the rest; 1-hour
  isochrones labelled (a label the legend or the summit marker would hide is
  dropped); edge-limited pixels hatched white over black, so the hatching shows
  on the dark colours; both base camps' routes (time_field.route_rc) with their
  times in the legend; Phase 3's mapped South Col route
  (data/routes/mapped_south_col.csv) dark with a white halo, for reference; the
  other named sites as small labelled points. An inset in the lower-left corner
  zooms on the summit area and draws the fastest route from each of those other
  sites (Camp 1-4, Balcony, South Summit; time_field.route_rc on the saved
  tree), each in its own colour, with its hours and length in the inset legend;
  a rectangle on the map marks the inset's area.
- plot_arrival_sides: each pixel coloured by the corridor its route arrives
  through (out["corridors"].label), DIRECT grey, SUMMIT_AREA white; the corridor
  circle; each corridor's trunk (pixels with upstream area >= trunk_min and that
  corridor's label) as line segments to their next pixels; each corridor
  labelled with its name (out["corridor_names"]), bearing and area share. A
  second panel zooms on the summit. The legend holds exactly one entry per
  corridor plus "direct" and "summit area", under a title saying a corridor is
  the final approach only; the circle, trunks and hatching are explained in the
  caption.
"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from scipy.spatial import cKDTree

from field_analysis import SUMMIT_AREA
from phase4_sites import NEPAL_BC, TIBET_BC
from terrain import FIG_DIR, ROOT
from time_field import route_rc

DPI = 200                                   # as Phases 1-3
MAPPED_ROUTE_CSV = ROOT / "data" / "routes" / "mapped_south_col.csv"
HOURS_VMAX_PERCENTILE = 99.0                # top of the hours colour scale
# One-hue sequential ramp (light = few hours), and the categorical slots in their fixed
# order (corridor id i takes slot i); both from the dataviz reference palette, validated.
HOURS_RAMP = ("#eef4fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
CORRIDOR_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
DIRECT_COLOR = "#9a9a96"
SUMMIT_AREA_COLOR = "#ffffff"
UNREACHABLE_COLOR = "#d9d9d6"
ROUTE_STYLE = {NEPAL_BC.name: dict(color="#e34948", marker="s"),
               TIBET_BC.name: dict(color="#eda100", marker="D")}
MAPPED_COLOR = "#1a1a1a"
SITE_LABEL_OFFSET_KM = 3.0                  # hours map: other sites' labels this far east of them
SITE_LABEL_STEP_KM = 1.3                    # ... stacked this far apart
INSET_BOUNDS = (0.015, 0.015, 0.47, 0.27)   # hours map: summit inset (axes fraction: x, y, w, h)
INSET_PAD_KM = 0.4                          # ... its area: the other sites' routes plus this margin
SITE_ROUTE_COLORS = ("#1baf7a", "#e87ba4", "#6250d6", "#eb6834", "#008300", "#ffffff")
HATCH = "////"
ZOOM_HALF_M = 3000.0                        # the arrival-sides zoom panel: summit +- 3 km
LABEL_OUT_M = 6000.0                        # corridor labels on the full map: this far out along the bearing
LABEL_TRY_DEG = (0, 12, -12, 24, -24, 36, -36, 48, -48)   # ... or turned by these (_label_xy)
TINT = 0.7                                  # corridor colours mixed with white (1 = pure), so relief shows


# ----------------------------------------------------------------- helpers ----

def _km_extent(wide):
    return [e / 1000 for e in wide.extent]


def _shade(wide, rgb):
    """Shade an (h, w, 3) colour layer by the terrain: Phase 1's light source and soft blend."""
    dx, dy = wide.res
    return LightSource(azdeg=315, altdeg=45).shade_rgb(rgb, wide.z, blend_mode="soft", vert_exag=1,
                                                       dx=dx, dy=dy)


def _style(ax, title):
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("easting (km, UTM 45N)")
    ax.set_ylabel("northing (km, UTM 45N)")
    ax.set_aspect("equal")


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    try:
        shown = path.relative_to(FIG_DIR.parent)
    except ValueError:
        shown = path
    print(f"wrote {shown}")


def _hatch_edge(ax, wide, mask, layers=(("black", 0.6),)):
    """Hatch the edge-limited pixels (no fill): one hatch pass per (colour, line width) in layers,
    drawn in order, so a wide black pass under a thin white one gives white hatching with a halo."""
    if not mask.any():
        return
    for color, lw in layers:
        with plt.rc_context({"hatch.color": color, "hatch.linewidth": lw}):
            cs = ax.contourf(wide.x / 1000, wide.y / 1000, mask.astype(np.uint8), levels=[0.5, 1.5],
                             colors="none", hatches=[HATCH])
            cs.set_edgecolor(color)
            cs.set_linewidth(0)


HALO_HATCH = (("black", 1.8), ("white", 0.7))      # the hours map: white hatching on dark colours


def _edge_patch(out, facecolor="none", hatch_color="black"):
    return Patch(facecolor=facecolor, edgecolor=hatch_color, hatch=HATCH, lw=0.6,
                 label=f"edge-limited, {out['edge_share']:.1%} of the map (route touches the map edge, within "
                       f"D = {out['reach_m']:.0f} m of it, or faster on a larger map)")


def _summit_xy(wide, out):
    r, c = out["summit"]
    return wide.x[c], wide.y[r]


def _halo(lw=2.5, color="white"):
    return [pe.Stroke(linewidth=lw, foreground=color), pe.Normal()]


def _mapped_route():
    """(x, y) of Phase 3's mapped South Col route (UTM m)."""
    xy = np.loadtxt(MAPPED_ROUTE_CSV, delimiter=",", skiprows=1, usecols=(0, 1), ndmin=2)
    return xy[:, 0], xy[:, 1]


def _sites(out, names):
    return [s for n in names for s in out["sites"] if s["name"] == n]


# ------------------------------------------------------------ hours to summit ----

def hours_to_summit_figure(wide, out):
    """The hours-to-summit map as a Figure (plot_hours_to_summit saves it)."""
    field = out["field64"]
    hours = field.hours
    fin = np.isfinite(hours)
    vmax = float(np.percentile(hours[fin], HOURS_VMAX_PERCENTILE)) if fin.any() else 1.0
    vmax = max(vmax, 1e-9)
    norm = Normalize(0.0, vmax, clip=True)
    cmap = LinearSegmentedColormap.from_list("hours", HOURS_RAMP)
    rgb = cmap(norm(np.where(fin, hours, 0.0)))[..., :3]
    rgb[~fin] = to_rgb(UNREACHABLE_COLOR)

    fig, ax = plt.subplots(figsize=(10.5, 11))
    extent = _km_extent(wide)
    ax.imshow(_shade(wide, rgb), extent=extent, interpolation="nearest")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(sm, ax=ax, shrink=0.75, pad=0.02, extend="max",
                 label=f"modelled walking hours to the summit (scale tops out at the "
                       f"{HOURS_VMAX_PERCENTILE:.0f}th percentile, {vmax:.1f} h)")

    xk, yk = wide.x / 1000, wide.y / 1000
    hmax = float(hours[fin].max()) if fin.any() else 0.0
    levels = np.arange(1.0, math.floor(hmax) + 1.0)
    mx, my = 0.03 * (extent[1] - extent[0]), 0.03 * (extent[3] - extent[2])
    iso_labels = []
    if levels.size:
        hh = np.where(fin, hours, np.nan)
        major = levels[levels % 5 == 0]
        minor = levels[levels % 5 != 0]
        for lev, lw, fs in ((minor, 0.45, 6.5), (major, 1.0, 7.5)):
            if not lev.size:
                continue
            cs = ax.contour(xk, yk, hh, levels=lev, colors="black", linewidths=lw)
            for t in ax.clabel(cs, fmt="%d h", fontsize=fs, inline=True, inline_spacing=3):
                x, y = t.get_position()
                if not (extent[0] + mx < x < extent[1] - mx and extent[2] + my < y < extent[3] - my):
                    t.remove()                    # clipped by the frame: leave the line unlabelled
                else:
                    t.set_path_effects(_halo(2.2))
                    iso_labels.append(t)

    _hatch_edge(ax, wide, out["edge_mask"], HALO_HATCH)

    handles = [Line2D([], [], color="black", lw=0.45, label="isochrones every hour (bold every 5 h)")]
    rx, ry = _mapped_route()
    handles += ax.plot(rx / 1000, ry / 1000, color=MAPPED_COLOR, lw=1.6, ls=(0, (4, 2)), zorder=3,
                       path_effects=_halo(3.6), label="Phase 3: mapped South Col route (OSM)")
    for s in _sites(out, (NEPAL_BC.name, TIBET_BC.name)):
        if s["rc"] is None or not math.isfinite(s["hours"]):
            continue
        rows, cols = route_rc(field, s["rc"])
        st = ROUTE_STYLE[s["name"]]
        handles += ax.plot(wide.x[cols] / 1000, wide.y[rows] / 1000, color=st["color"], lw=1.8, zorder=4,
                           path_effects=_halo(3.2),
                           label=f"{s['name']}: {s['hours']:.2f} h, {s['length_km']:.1f} km (fastest route)")
        ax.plot(wide.x[cols[0]] / 1000, wide.y[rows[0]] / 1000, st["marker"], ms=8, mfc=st["color"],
                mec="black", mew=0.9, zorder=6)
    sx, sy = _summit_xy(wide, out)
    others = [s for s in out["sites"] if s["name"] not in ROUTE_STYLE and s["rc"] is not None]
    if others:
        handles += _plot_other_sites(ax, wide, others)
        _site_routes_inset(ax, wide, out, others)
    summit_marker = ax.plot(sx / 1000, sy / 1000, "^", ms=10, mfc="white", mec="black", mew=1.0, zorder=6,
                            ls="none", label=f"summit pixel ({wide.z[out['summit']]:.0f} m)")
    handles += summit_marker
    with plt.rc_context({"hatch.color": "white"}):
        handles.append(_edge_patch(out, facecolor=HOURS_RAMP[-2], hatch_color="white"))

    legend = ax.legend(handles=handles, loc="upper left", fontsize=7.5, framealpha=0.9)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    _drop_hidden(fig, iso_labels, [legend, *summit_marker])
    _style(ax, "Phase 4: modelled walking hours to Everest's summit from every pixel")
    fig.tight_layout()
    return fig


def _site_routes_inset(ax, wide, out, sites):
    """The summit inset of the hours map: the fastest route from each site in sites (out["field64"]
    tree), on the same shaded hours layer (the main axes' first image), with the summit marker and
    a legend of each route's hours and length. A rectangle on ax marks the inset's area."""
    field = out["field64"]
    img = ax.get_images()[0]
    routes = []
    for s in sites:
        if not math.isfinite(s["hours"]):
            continue
        rows, cols = route_rc(field, s["rc"])
        routes.append((s, wide.x[cols] / 1000, wide.y[rows] / 1000))
    if not routes:
        return None
    sx, sy = (v / 1000 for v in _summit_xy(wide, out))
    xs = np.concatenate([r[1] for r in routes] + [[sx]])
    ys = np.concatenate([r[2] for r in routes] + [[sy]])
    x0, x1 = xs.min() - INSET_PAD_KM, xs.max() + INSET_PAD_KM
    y0, y1 = ys.min() - INSET_PAD_KM, ys.max() + INSET_PAD_KM
    # widen the short side so the inset keeps the map's scale in both directions
    ax.apply_aspect()
    bw, bh = INSET_BOUNDS[2] * ax.get_position().width, INSET_BOUNDS[3] * ax.get_position().height
    want = (bw * ax.figure.get_figwidth()) / (bh * ax.figure.get_figheight())     # width / height
    if (x1 - x0) / (y1 - y0) < want:
        cx, half = (x0 + x1) / 2, (y1 - y0) * want / 2
        x0, x1 = cx - half, cx + half
    else:
        cy, half = (y0 + y1) / 2, (x1 - x0) / want / 2
        y0, y1 = cy - half, cy + half
    ins = ax.inset_axes(INSET_BOUNDS, zorder=8)
    ins.imshow(img.get_array(), extent=img.get_extent(), interpolation="nearest")
    hs = []
    for k, (s, x, y) in enumerate(routes):
        c = SITE_ROUTE_COLORS[k % len(SITE_ROUTE_COLORS)]
        hs += ins.plot(x, y, color=c, lw=1.6, path_effects=_halo(3.0, "black"), zorder=3,
                       label=f"{s['name']}: {s['hours']:.2f} h, {s['length_km']:.1f} km")
        ins.plot(x[0], y[0], "o", ms=4.5, mfc=c, mec="black", mew=0.8, zorder=4)
    ins.plot(sx, sy, "^", ms=8, mfc="white", mec="black", mew=0.9, zorder=5)
    ins.set_xlim(x0, x1)
    ins.set_ylim(y0, y1)
    ins.set_aspect("equal", adjustable="box")
    ins.set_xticks([])
    ins.set_yticks([])
    bx, by = x1 - 0.25 - 1.0, y0 + 0.25                       # 1 km scale bar, lower right
    ins.plot([bx, bx + 1.0], [by, by], color="black", lw=2.0, solid_capstyle="butt",
             path_effects=_halo(3.5), zorder=6)
    ins.text(bx + 0.5, by + 0.08, "1 km", ha="center", va="bottom", fontsize=6.5, zorder=6,
             path_effects=_halo(2.2))
    ins.legend(handles=hs, loc="lower left", bbox_to_anchor=(1.01, 0.0), fontsize=6, framealpha=0.9,
               handlelength=1.5, borderaxespad=0.0,
               title="summit area: fastest routes from the Phase 3 waypoints", title_fontsize=6.5)
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.0, ls="--",
                               zorder=5, path_effects=_halo(2.2, "black")))
    return ins


def _plot_other_sites(ax, wide, sites):
    """The named sites other than the base camps as small points, labelled in a column
    SITE_LABEL_OFFSET_KM east of the easternmost one, top to bottom in northing order, with
    leader lines. Returns the legend handles."""
    xs = np.array([wide.x[s["rc"][1]] / 1000 for s in sites])
    ys = np.array([wide.y[s["rc"][0]] / 1000 for s in sites])
    order = np.argsort(-ys)
    lx = xs.max() + SITE_LABEL_OFFSET_KM
    ly = ys.mean() + SITE_LABEL_STEP_KM * ((len(sites) - 1) / 2 - np.arange(len(sites)))
    for k, j in enumerate(order):
        s = sites[j]
        hours = f" {s['hours']:.1f} h" if math.isfinite(s["hours"]) else ""
        ax.annotate(f"{s['name']}{hours}", (xs[j], ys[j]), xytext=(lx, ly[k]), fontsize=6.5,
                    va="center", ha="left", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.3", lw=0.5, alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.5, shrinkA=0, shrinkB=2))
    return ax.plot(xs, ys, "o", ms=3.5, mfc="white", mec="black", mew=0.8, ls="none", zorder=7,
                   label="other named sites (Phase 3 waypoints), with their hours; their routes: inset")


def _drop_hidden(fig, texts, artists):
    """Remove the texts whose box overlaps any of artists' boxes (display coordinates)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_window_extent(renderer) for a in artists]
    for t in texts:
        if any(t.get_window_extent(renderer).overlaps(b) for b in boxes):
            t.remove()


def plot_hours_to_summit(wide, out, path):
    """Map of out["field64"].hours on the wide grid, with the base camps' routes."""
    _save(hours_to_summit_figure(wide, out), path)


# ------------------------------------------------------------- arrival sides ----

def _tint(i):
    """Corridor i's fill: its categorical colour mixed with white (TINT)."""
    return TINT * np.array(to_rgb(CORRIDOR_COLORS[i])) + (1 - TINT)


def _corridor_rgb(label, n):
    if n > len(CORRIDOR_COLORS):
        raise ValueError(f"{n} corridors, but only {len(CORRIDOR_COLORS)} categorical colours")
    rgb = np.empty(label.shape + (3,))
    rgb[...] = to_rgb(DIRECT_COLOR)
    rgb[label == SUMMIT_AREA] = to_rgb(SUMMIT_AREA_COLOR)
    for i in range(n):
        rgb[label == i] = _tint(i)
    return rgb


def _trunk_segments(wide, out, i):
    """Line segments (km) from every trunk pixel of corridor i to its next pixel."""
    c = out["corridors"]
    sel = np.flatnonzero(((out["upstream"] >= c.trunk_min) & (c.label == i)).ravel())
    nxt = np.asarray(out["field64"].next_idx).ravel()[sel]
    sel, nxt = sel[nxt >= 0], nxt[nxt >= 0]
    w = c.label.shape[1]
    x, y = wide.x / 1000, wide.y / 1000
    p = np.column_stack([x[sel % w], y[sel // w]])
    q = np.column_stack([x[nxt % w], y[nxt // w]])
    return np.stack([p, q], axis=1)


def _corridor_text(out, i):
    c = out["corridors"]
    name = out.get("corridor_names", {}).get(i, f"corridor {i}")
    return f"{name}: {c.bearings_deg[i]:.0f}°, {(c.label == i).mean():.1%} of the map"


def _draw_sides(ax, wide, out, shaded, extent, segments):
    c = out["corridors"]
    ax.imshow(shaded, extent=extent, interpolation="nearest")
    _hatch_edge(ax, wide, out["edge_mask"])
    for seg in segments:
        ax.add_collection(LineCollection(seg, colors="black", linewidths=1.3, capstyle="round", zorder=3))
    sx, sy = _summit_xy(wide, out)
    ax.add_patch(Circle((sx / 1000, sy / 1000), c.radius_m / 1000, fill=False, ec="black", lw=1.0,
                        ls=(0, (3, 2)), zorder=4))
    ax.plot(sx / 1000, sy / 1000, "^", ms=7, mfc="white", mec="black", mew=0.9, zorder=5)


def _label_xy(ax, wide, out, i, text, dist_m, fontsize, trunks):
    """Where to put corridor i's label (km): out from the summit along its bearing, turned by up to
    48 deg and at 0.6 to 1.6 times dist_m; among the candidates whose centre lies in the corridor and
    whose box stays in the frame, the nearest one (fewest turns) whose box clears every trunk by a
    line height, else the one that clears them most. trunks: cKDTree of trunk segment midpoints (km)."""
    c = out["corridors"]
    sx, sy = _summit_xy(wide, out)
    h, w = c.label.shape
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.apply_aspect()
    kpp = (xlim[1] - xlim[0]) / (ax.get_position().width * ax.figure.get_figwidth() * 72)   # km per point
    lines = text.split("\n")
    hw = (max(len(t) for t in lines) * 0.55 * fontsize / 2 + 4) * kpp      # box half-width, half-height (km)
    hh = (len(lines) * 1.25 * fontsize / 2 + 4) * kpp
    bx, by = np.meshgrid(np.linspace(-hw, hw, 9), np.linspace(-hh, hh, 3))
    best = None
    for k, (f, turn) in enumerate((f, t) for f in (1.0, 0.8, 1.3, 0.6, 1.6) for t in LABEL_TRY_DEG):
        t = math.radians(c.bearings_deg[i] + turn)
        x = (sx + f * dist_m * math.sin(t)) / 1000
        y = (sy + f * dist_m * math.cos(t)) / 1000
        if not (xlim[0] + hw < x < xlim[1] - hw and ylim[0] + hh < y < ylim[1] - hh):
            continue
        r, col = wide.rowcol(x * 1000, y * 1000)
        if not (0 <= r < h and 0 <= col < w and c.label[r, col] == i):
            continue
        clear = (float(trunks.query(np.column_stack([x + bx.ravel(), y + by.ravel()]))[0].min())
                 if trunks is not None else math.inf)
        ok = clear >= 2 * hh / len(lines)
        score = (ok, -k if ok else clear)
        if best is None or score > best[0]:
            best = (score, x, y)
    if best is None:                                  # no candidate fits: the bearing, clamped to the frame
        t = math.radians(c.bearings_deg[i])
        x = min(max((sx + dist_m * math.sin(t)) / 1000, xlim[0] + hw), xlim[1] - hw)
        y = min(max((sy + dist_m * math.cos(t)) / 1000, ylim[0] + hh), ylim[1] - hh)
        return x, y
    return best[1], best[2]


def _label_corridors(ax, wide, out, dist_m, fontsize, trunks):
    c = out["corridors"]
    for i in range(len(c.bearings_deg)):
        text = _corridor_text(out, i).replace(": ", "\n", 1)
        x, y = _label_xy(ax, wide, out, i, text, dist_m, fontsize, trunks)
        ax.annotate(text, (x, y), ha="center", va="center", fontsize=fontsize, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=CORRIDOR_COLORS[i], lw=1.5, alpha=0.9))


def arrival_sides_figure(wide, out):
    """The arrival-sides map as a Figure (plot_arrival_sides saves it). axes[0] is the full map
    and holds the legend; axes[1] zooms on the summit."""
    c = out["corridors"]
    n = len(c.bearings_deg)
    shaded = _shade(wide, _corridor_rgb(c.label, n))
    extent = _km_extent(wide)
    segments = [_trunk_segments(wide, out, i) for i in range(n)]
    mids = np.concatenate([s.mean(axis=1) for s in segments]) if n else np.empty((0, 2))
    trunks = cKDTree(mids) if len(mids) else None
    fig, (ax, az) = plt.subplots(1, 2, figsize=(17, 9.6), gridspec_kw=dict(width_ratios=[1.0, 1.0]))

    _draw_sides(ax, wide, out, shaded, extent, segments)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    _label_corridors(ax, wide, out, LABEL_OUT_M, 8, trunks)
    _style(ax, "Arrival sides: the corridor each pixel's fastest route reaches the summit through")

    sx, sy = _summit_xy(wide, out)
    zx = (max(extent[0], (sx - ZOOM_HALF_M) / 1000), min(extent[1], (sx + ZOOM_HALF_M) / 1000))
    zy = (max(extent[2], (sy - ZOOM_HALF_M) / 1000), min(extent[3], (sy + ZOOM_HALF_M) / 1000))
    _draw_sides(az, wide, out, shaded, extent, segments)
    az.set_xlim(zx)
    az.set_ylim(zy)
    _label_corridors(az, wide, out, min(ZOOM_HALF_M * 0.6, 4 * c.radius_m), 8, trunks)
    _style(az, f"Zoom: summit ± {ZOOM_HALF_M / 1000:.0f} km, with the {c.radius_m:.0f} m circle")
    ax.add_patch(plt.Rectangle((zx[0], zy[0]), zx[1] - zx[0], zy[1] - zy[0], fill=False, ec="black", lw=0.8,
                               zorder=6))

    handles = [Patch(fc=_tint(i), ec="black", lw=0.5, label=_corridor_text(out, i)) for i in range(n)]
    handles += [Patch(fc=DIRECT_COLOR, ec="black", lw=0.5, label="direct"),
                Patch(fc=SUMMIT_AREA_COLOR, ec="black", lw=0.5, label="summit area")]
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.9,
              title="final approach: where each pixel's route last enters the circle", title_fontsize=8)
    fig.text(0.01, 0.01,
             f"Black lines: each corridor's trunk, the pixels its routes funnel through (upstream area >= "
             f"{c.trunk_min} px, {c.trunk_min / c.label.size:.0%} of the map). Dashed circle: "
             f"{c.radius_m:.0f} m around the summit pixel; a route's corridor is its final approach, where it last "
             f"enters the circle, not the valley it starts in; "
             f"\"direct\" means it enters off every trunk. Hatched: edge-limited "
             f"({out['edge_share']:.1%}; route touches the map edge, within D = {out['reach_m']:.0f} m of it, "
             f"or more than 1% faster on a larger map).",
             fontsize=8, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def plot_arrival_sides(wide, out, path):
    """Map of out["corridors"].label: the corridor each pixel's route arrives through."""
    _save(arrival_sides_figure(wide, out), path)
