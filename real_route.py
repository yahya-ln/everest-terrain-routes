"""The mapped South Col climbing route, from published sources.

data/routes/south_col_waypoints.csv holds one row per vertex, in climbing
order from Base Camp to the summit. Named rows (Base Camp, Camp 1-4,
Balcony, South Summit, Summit) carry a published altitude and come from
peer-reviewed station/sample tables or OpenStreetMap nodes. Rows named
"track" have no altitude: they are the vertices of the OpenStreetMap route
relation "Everest South Col", which was traced from aggregated GPS tracks
(Strava heatmap). Every row's `source` column says where it came from.

real_route builds the route from the Base Camp row, then every track row in
CSV order, then the Summit row: the mapped track is the route. It is a line
traced from aggregated activity, a reference corridor, not one expedition's
trajectory. Extraction from the source: OSM relation v11's five member ways
chained into one 611-vertex line (vertices 0-610); vertices 0-26 lie in the
camp area before the Base Camp site's projection onto the line and are
dropped; vertex 610 is the summit node 164979149, written as the Summit row;
the 583 vertices 27-609 are the track rows. The Base Camp row is a
snow-sampling site (Napper et al. 2020), off the line, so the route's first
segment is a straight connector to the mapped track that is not in the source
(track_connectors reports it). The other named waypoints (Camp 1 ... South Summit) are not route
vertices - inserting them made out-and-back detours of up to ~200 m - but
height-validation points, drawn as markers on the map and 3D view.

validate_waypoints reads the DEM height at each named waypoint with the
same bilinear interpolation the route judge uses, and compares it with the
published altitude. The DEM reads about 110 m low at sharp summits, so for
the Summit and South Summit the comparison is with the published altitude
minus SUMMIT_DEFICIT_M as well: it passes if either comparison does. Every
other waypoint is compared with its published altitude as is. Both comparisons
are reported: a sharp summit that fails the raw check but passes with the
allowance is "qualified", not "ok".
"""
import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from route_search import Route
from terrain import BOX, DEM, ROOT, to_utm

WAYPOINTS_CSV = ROOT / "data" / "routes" / "south_col_waypoints.csv"

# Spec: "each named waypoint's DEM height must be within 150 m of its published
# altitude. Allow for the DEM's ~110 m deficit near sharp summits." Measured:
# the DEM's highest pixel is 8,736 m against the published 8,848.86 m summit.
SUMMIT_DEFICIT_M = 110.0
SHARP_SUMMITS = {"Summit", "South Summit"}

ROUTE_NAME = "Mapped (South Col)"
ROUTE_NOTE = (
    "Vertices in climbing order: the Base Camp waypoint (a snow-sampling site), a straight "
    "connector to the mapped track, then the OpenStreetMap relation 17822898 'Everest South "
    "Col' v11 vertices 27-609 (traced from the Strava heatmap; vertices 0-26, in the camp "
    "area, dropped), then the Summit waypoint (the track's last vertex, node 164979149); "
    "straight lines in plan view between consecutive vertices. "
    "The interior named waypoints (Camp 1-4, Balcony, South Summit) are height-validation "
    "markers, not route vertices. Named waypoints: Napper et al. 2020 (Base Camp, Camp 1), "
    "Khadka et al. 2026 ESSD weather stations (Camp 2, Camp 4/South Col, Balcony), "
    "OpenStreetMap nodes (Camp 3, South Summit, Summit)."
)
TRACK = "track"

# SHA-256 of the waypoint CSV's ordered rows (reference_digest), frozen after
# tools/check_osm_extraction.py rebuilt the track from OSM relation 17822898 v11
# on 2026-11-24 and matched every row (vertices 27-609, in order, exact
# coordinates). The pipeline fails if the CSV no longer matches: a reordered,
# dropped or moved row changes the mapped route's time without failing any
# other check. After a deliberate change to the CSV, rerun that tool, then
# update this value.
MAPPED_ROUTE_SHA256 = "a166ff0c61eb6702095a98e6e5458a480241e9fc8d7d473c67e79655586da290"

# What each reference marker is, beside its height check (reported in the waypoint table).
MARKER_NOTES = {
    "Base Camp": "snow-sampling site (Napper et al. 2020, Table 1), not a point on the track",
    "Camp 1": "snow-sampling site (Napper et al. 2020, Table 1)",
    "Camp 3": "mapped marker, elevation agreement only (OSM position tagged SRTM v3, "
              "another elevation model)",
    "South Summit": "mapped marker; the DEM shows no distinct South Summit along the track",
}


class WaypointCheck(NamedTuple):
    name: str
    dem_m: float
    published_m: float
    ok: bool              # passes the check that gates outputs (with the allowance, if any)
    raw_ok: bool          # passes against the raw published altitude
    allowance_m: float    # SUMMIT_DEFICIT_M for SHARP_SUMMITS, else 0
    status: str           # "ok", "qualified" (raw fails, allowance passes) or "FAILED"


@dataclass
class Waypoint:
    name: str
    lat: float
    lon: float
    published_alt_m: float | None    # None for intermediate track points
    source: str


def load_waypoints(path=WAYPOINTS_CSV) -> list[Waypoint]:
    """Read the waypoint CSV. Raises ValueError naming any row outside terrain.BOX."""
    wps = []
    with open(Path(path), newline="", encoding="utf-8") as fh:
        for line_no, row in enumerate(csv.DictReader(fh), start=2):
            name = row["name"].strip()
            try:
                lat, lon = float(row["lat"]), float(row["lon"])
                alt = row["published_alt_m"].strip()
                alt = float(alt) if alt else None
            except (TypeError, ValueError) as e:
                raise ValueError(f"{path} line {line_no} ({name!r}): bad number: {e}") from None
            if not (BOX["south"] <= lat <= BOX["north"] and BOX["west"] <= lon <= BOX["east"]):
                raise ValueError(
                    f"{path} line {line_no} ({name!r}): lat={lat}, lon={lon} is outside the "
                    f"working box {BOX} - lat/lon swapped or mistyped?")
            wps.append(Waypoint(name, lat, lon, alt, row["source"].strip()))
    return wps


def reference_digest(wps) -> str:
    """SHA-256 of the waypoints' names, coordinates and altitudes, in order."""
    text = "\n".join(f"{w.name}|{w.lat!r}|{w.lon!r}|{w.published_alt_m!r}" for w in wps)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_waypoints(dem: DEM, wps, tol_m: float = 150.0) -> list[WaypointCheck]:
    """A WaypointCheck for each waypoint with a published altitude.

    ok is True when the DEM height is within tol_m of the published altitude,
    or, for a waypoint named in SHARP_SUMMITS, within tol_m of the published
    altitude minus SUMMIT_DEFICIT_M. raw_ok always compares with the raw
    published altitude. published_m is always the raw published altitude. A
    waypoint off the grid reads NaN and is neither ok nor raw_ok.
    """
    named = [w for w in wps if w.published_alt_m is not None]
    if not named:
        return []
    f = RegularGridInterpolator((dem.y[::-1], dem.x), dem.z[::-1], method="linear",
                                bounds_error=False, fill_value=np.nan)
    x, y = to_utm(np.array([w.lon for w in named]), np.array([w.lat for w in named]))
    z = f(np.column_stack([y, x]))
    rows = []
    for w, dem_m in zip(named, z):
        dem_m = float(dem_m)
        allowance = SUMMIT_DEFICIT_M if w.name in SHARP_SUMMITS else 0.0
        finite = not math.isnan(dem_m)
        raw_ok = bool(finite and abs(dem_m - w.published_alt_m) <= tol_m)
        ok = raw_ok or bool(finite and abs(dem_m - (w.published_alt_m - allowance)) <= tol_m)
        status = "ok" if ok and raw_ok else ("qualified" if ok else "FAILED")
        rows.append(WaypointCheck(w.name, dem_m, float(w.published_alt_m), ok, raw_ok,
                                  allowance, status))
    return rows


def real_route(wps) -> Route:
    """The Base Camp waypoint, every track row in CSV order, then the Summit
    waypoint, as a UTM polyline start -> end. Interior named waypoints are not
    vertices. Raises ValueError if Base Camp or Summit is missing, or if there
    are no track rows (the route would be a straight line, not the mapped one)."""
    ends = {}
    for name in ("Base Camp", "Summit"):
        found = [w for w in wps if w.name == name]
        if not found:
            raise ValueError(f"no {name!r} waypoint: the real route runs Base Camp -> Summit")
        ends[name] = found[0]
    track = [w for w in wps if w.name == TRACK]
    if not track:
        raise ValueError("no track rows: without the mapped track the route would be a straight "
                         "Base Camp -> Summit line")
    pts = [ends["Base Camp"], *track, ends["Summit"]]
    x, y = to_utm(np.array([w.lon for w in pts]), np.array([w.lat for w in pts]))
    return Route(ROUTE_NAME, np.asarray(x, float), np.asarray(y, float), note=ROUTE_NOTE)


def track_connectors(route: Route) -> dict:
    """Plan-view lengths (m) of the route's first segment (Base Camp site ->
    first track vertex: a connector not in the source), its last segment
    (last kept track vertex -> Summit row, the source line's own last
    segment) and the longest segment between track vertices."""
    seg = np.hypot(np.diff(route.x), np.diff(route.y))
    return dict(start_connector_m=float(seg[0]), end_segment_m=float(seg[-1]),
                max_track_segment_m=float(seg[1:-1].max()) if len(seg) > 2 else 0.0,
                n_track=len(route.x) - 2)
