from phase4_sites import TIBET_BC, named_sites
from terrain import to_utm
from wide_dem import WIDE_BOX


def test_sites_are_named_and_sourced():
    names = [s.name for s in named_sites()]
    assert names[:2] == ["Nepal Base Camp", "Tibet Base Camp"]
    assert names[2:] == ["Camp 1", "Camp 2", "Camp 3", "Camp 4", "Balcony", "South Summit"]
    assert all(s.source.strip() for s in named_sites())


def test_tibet_base_camp_is_north_of_everest_and_inside_the_wide_box():
    s = TIBET_BC
    assert WIDE_BOX["south"] < s.lat < WIDE_BOX["north"] - 0.05      # >= ~5.5 km from the north edge
    assert WIDE_BOX["west"] < s.lon < WIDE_BOX["east"] and s.lat > 28.05
    assert s.published_alt_m is not None and 4800 < s.published_alt_m < 5400


def test_pipeline_tibet_base_camp_height_matches_the_wide_dem(wide_build):
    wide, _ = wide_build
    x, y = to_utm(TIBET_BC.lon, TIBET_BC.lat)
    r, c = wide.rowcol(x[0], y[0])
    assert abs(wide.z[r, c] - TIBET_BC.published_alt_m) <= 150.0
