import numpy as np
import pytest

from real_route import (MAPPED_ROUTE_SHA256, ROUTE_NAME, reference_digest, SUMMIT_DEFICIT_M, Waypoint, load_waypoints, real_route,
                        track_connectors, validate_waypoints)
from route_judge import judge
from terrain import load_dem, to_lonlat, to_utm


def test_csv_has_required_named_waypoints_in_order():
    names = [w.name for w in load_waypoints() if w.published_alt_m is not None]
    assert names == ["Base Camp", "Camp 1", "Camp 2", "Camp 3", "Camp 4",
                     "Balcony", "South Summit", "Summit"]
    assert all(w.source.strip() for w in load_waypoints())


def test_every_named_waypoint_matches_dem_height():
    rows = validate_waypoints(load_dem(), load_waypoints())
    bad = [r for r in rows if not r[3]]
    assert not bad, f"waypoints off by more than 150 m: {bad}"


def test_validation_flags_a_wrong_height(make_dem):
    dem = make_dem(np.full((10, 10), 5000.0))
    lon, lat = to_lonlat(dem.x[5], dem.y[5])
    rows = validate_waypoints(dem, [Waypoint("X", lat[0], lon[0], 5400.0, "test")])
    assert rows[0][3] is False


def test_summit_allowance_applies_only_to_sharp_summits(make_dem):
    dem = make_dem(np.full((10, 10), 5000.0))
    lon, lat = to_lonlat(dem.x[5], dem.y[5])
    rows = validate_waypoints(dem, [Waypoint("Summit", lat[0], lon[0], 5200.0, "test"),
                                    Waypoint("Camp 3", lat[0], lon[0], 5200.0, "test"),
                                    Waypoint("Summit", lat[0], lon[0], 5300.0, "test")])
    assert [r[3] for r in rows] == [True, False, False]
    assert [r[2] for r in rows] == [5200.0, 5200.0, 5300.0]     # raw published altitude returned


def test_swapped_or_out_of_box_coordinates_raise(tmp_path):                       # Review Focus 3
    p = tmp_path / "w.csv"
    p.write_text("name,lat,lon,published_alt_m,source\nBase Camp,86.8528,28.0026,5364,x\n")
    with pytest.raises(ValueError, match="Base Camp"):
        load_waypoints(p)


def test_real_route_is_ordered_and_on_grid():
    r = real_route(load_waypoints())
    judge(load_dem(), r.x, r.y)              # raises if any vertex is off the grid
    assert r.name == ROUTE_NAME == "Mapped (South Col)" and len(r.x) >= 8


def test_real_route_is_the_track_from_base_camp_to_summit():               # final review Important 1
    wps = load_waypoints()
    r = real_route(wps)
    named = {w.name: w for w in wps if w.published_alt_m is not None}
    track = [w for w in wps if w.name == "track"]
    assert len(r.x) == len(track) + 2
    ex, ey = to_utm(np.array([named["Base Camp"].lon] + [w.lon for w in track] + [named["Summit"].lon]),
                    np.array([named["Base Camp"].lat] + [w.lat for w in track] + [named["Summit"].lat]))
    assert np.array_equal(r.x, ex) and np.array_equal(r.y, ey)     # BC first, track in order, Summit last
    for name in ("Camp 1", "Camp 2", "Camp 3", "Camp 4", "Balcony", "South Summit"):
        cx, cy = to_utm(np.array([named[name].lon]), np.array([named[name].lat]))
        assert not np.any((r.x == cx[0]) & (r.y == cy[0])), f"{name} is a route vertex"
    assert "not route vertices" in r.note


def test_real_route_needs_base_camp_and_summit():
    t = Waypoint("track", 28.0, 86.9, None, "t")
    bc, top = Waypoint("Base Camp", 28.0, 86.85, 5300.0, "s"), Waypoint("Summit", 27.98, 86.92, 8848.0, "s")
    assert len(real_route([bc, t, top]).x) == 3
    with pytest.raises(ValueError, match="Summit"):
        real_route([bc, t])
    with pytest.raises(ValueError, match="Base Camp"):
        real_route([t, top])


# ---- review 2026-11-24 ----

def test_real_route_rejects_a_missing_track():
    bc, top = Waypoint("Base Camp", 28.0, 86.85, 5300.0, "s"), Waypoint("Summit", 27.98, 86.92, 8848.0, "s")
    camp = Waypoint("Camp 1", 27.99, 86.88, 6000.0, "s")
    with pytest.raises(ValueError, match="no track rows"):
        real_route([bc, camp, top])                    # endpoints only: not a mapped route


def test_raw_and_adjusted_checks_are_both_reported(make_dem):
    dem = make_dem(np.full((10, 10), 5000.0))
    lon, lat = to_lonlat(dem.x[5], dem.y[5])
    rows = validate_waypoints(dem, [Waypoint("South Summit", lat[0], lon[0], 5178.0, "t"),  # -178 raw
                                    Waypoint("Summit", lat[0], lon[0], 5136.0, "t"),        # -136 raw
                                    Waypoint("Camp 3", lat[0], lon[0], 5178.0, "t"),
                                    Waypoint("South Summit", lat[0], lon[0], 5300.0, "t")]) # -300 raw
    assert [(r.ok, r.raw_ok, r.status) for r in rows] == [
        (True, False, "qualified"), (True, True, "ok"), (False, False, "FAILED"),
        (False, False, "FAILED")]
    assert [r.allowance_m for r in rows] == [SUMMIT_DEFICIT_M, SUMMIT_DEFICIT_M, 0.0, SUMMIT_DEFICIT_M]


def test_south_summit_is_qualified_not_ok():
    rows = {r.name: r for r in validate_waypoints(load_dem(), load_waypoints())}
    assert rows["South Summit"].status == "qualified" and not rows["South Summit"].raw_ok
    assert all(r.status == "ok" for n, r in rows.items() if n != "South Summit")


def test_track_rows_are_the_declared_extraction():
    wps = load_waypoints()
    track = [w for w in wps if w.name == "track"]
    assert len(track) == 583                           # OSM v11 vertices 27-609
    nodes = [w.source.rsplit("node ", 1)[1].split()[0] for w in track]
    assert len(set(nodes)) == len(nodes)
    assert all("relation 17822898" in w.source and "v11" in w.source for w in track)
    summit = next(w for w in wps if w.name == "Summit")
    assert "node 164979149" in summit.source and "164979149" not in nodes   # vertex 610 is the Summit row


def test_track_connectors_are_measured():
    c = track_connectors(real_route(load_waypoints()))
    assert c["n_track"] == 583
    assert c["start_connector_m"] == pytest.approx(241.4, abs=0.5)   # Base Camp site -> mapped track
    assert c["max_track_segment_m"] < c["start_connector_m"]


def test_production_csv_matches_the_frozen_extraction():                 # follow-up review
    wps = load_waypoints()
    assert reference_digest(wps) == MAPPED_ROUTE_SHA256
    i = next(k for k, w in enumerate(wps) if w.name == "track") + 300
    wps[i], wps[i + 1] = wps[i + 1], wps[i]
    assert reference_digest(wps) != MAPPED_ROUTE_SHA256        # an adjacent swap is caught


def test_a_sharp_summit_reading_high_passes_on_its_raw_check(make_dem):
    """Raw OR adjusted, as documented: 50 m above the reference passes raw (the adjusted
    comparison, 160 m, alone would fail it)."""
    dem = make_dem(np.full((10, 10), 5050.0))
    lon, lat = to_lonlat(dem.x[5], dem.y[5])
    (r,) = validate_waypoints(dem, [Waypoint("South Summit", lat[0], lon[0], 5000.0, "t")])
    assert (r.ok, r.raw_ok, r.status) == (True, True, "ok")
