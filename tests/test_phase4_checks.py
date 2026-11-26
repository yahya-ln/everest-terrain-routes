"""Fast checks of phase4_map's check order, decisions and publishing (synthetic maps).

The wide map is a ring wall (conftest.ring_wall) at 10 m: a dome summit inside a
300 m one-pixel cliff ring with ramps at bearings 30, 150 and 270 degrees. It is
georeferenced in EPSG:32645 near the real coordinates. The base map is a block of
a slightly larger ring-wall array: it starts 40 rows south of the wide map's north
edge and is 3 columns wider on each side, so, as on the real maps, the overlap is
an intersection and base_offset_rc has a negative column. Sites are placed on pixel
centres and given as lat/lon (terrain.to_lonlat), so run() sees real-looking sites.

The Phase 3 margin and the shrink border are set small (phase4_map's production
constants stay 200 and 80 px); run() gets stand-in figures, and
test_figures_render_on_the_synthetic_run draws the real ones from the shared run.
A run takes a few seconds.
No test name here contains "pipeline", so these run in main()'s pre-run.
"""
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import rasterio
import rasterio.transform

import phase4_map
import publishing
from conftest import ring_wall
from phase4_sites import Site
from route_search import fastest_route
from terrain import DEM, to_lonlat
from time_field import TimeField

RES = 10.0
N = 200                                  # wide map: N x N px, summit at (100, 100)
PAD = 3                                  # the base map is PAD columns wider on each side
X0, Y0 = 480_000.0, 3_100_000.0          # wide map's north-west corner (UTM 45N)
BASE_ROW0 = 40                           # the base map's first row in wide rows
SUMMIT = (100, 100)
MARGIN_PX = 8                            # test value of phase4_map.PHASE3_MARGIN_PX
EXP = 12                                 # the expanded map: EXP px more on every side
SHRINK = 10                              # test value of phase4_map.SHRINK_PX

# Site pixels on the wide grid. Nepal Base Camp lies on the west ramp's line (bearing 270),
# so Phase 3's window holds the fastest route; in the east (bearing 90) no ramp is inside
# the window, which then only offers the cliff, while the whole map has the 30 and 150
# degree ramps.
NEPAL_WEST, NEPAL_EAST, NEPAL_OFF_WINDOW = (100, 15), (100, 185), (100, 195)
SITES = {"Nepal Base Camp": NEPAL_WEST, "Tibet Base Camp": (15, 100),
         "Camp 1": (100, 40), "South Summit": (100, 98)}


def _ring(n):
    return ring_wall(n, res=RES, wall_r=600.0, step=300.0)


def synthetic_maps(base_offset_m=0.0):
    """(wide, base): wide is _ring(N); base is the same terrain, rows BASE_ROW0.. and
    columns -PAD..N+PAD of the wide grid, plus base_offset_m everywhere."""
    big = _ring(N + 2 * PAD)                                     # centre (N/2 + PAD, N/2 + PAD)
    wide = DEM(z=big[PAD:PAD + N, PAD:PAD + N].copy(),
               transform=rasterio.transform.from_origin(X0, Y0, RES, RES), crs="EPSG:32645")
    base = DEM(z=big[PAD + BASE_ROW0:PAD + N, :] + base_offset_m,
               transform=rasterio.transform.from_origin(X0 - PAD * RES, Y0 - BASE_ROW0 * RES, RES, RES),
               crs="EPSG:32645")
    assert phase4_map.base_offset_rc(wide, base) == (BASE_ROW0, -PAD)
    return wide, base


def synthetic_expanded(pad=EXP, overlap_offset_m=0.0):
    """(expanded DEM, []): the same ring-wall terrain, pad px larger on every side, plus
    overlap_offset_m on the pixels it shares with the wide map (which embed_wide overwrites)."""
    z = _ring(N + 2 * pad)
    z[pad:pad + N, pad:pad + N] += overlap_offset_m
    return DEM(z=z, transform=rasterio.transform.from_origin(X0 - pad * RES, Y0 + pad * RES, RES, RES),
               crs="EPSG:32645"), []


def latlon(dem, rc):
    lon, lat = to_lonlat(dem.x[rc[1]], dem.y[rc[0]])
    return float(lat[0]), float(lon[0])


def summit_latlon_of_synthetic():
    return latlon(synthetic_maps()[0], SUMMIT)


def synthetic_sites(wide, overrides=None):
    pix = dict(SITES, **(overrides or {}))
    return [Site(name, *latlon(wide, rc), None, "synthetic") for name, rc in pix.items()]


def fake_png(*a, **k):                    # never render in tests: write a stand-in
    next(v for v in a if isinstance(v, Path)).write_text("png")


def install(monkeypatch, tmp_path):
    monkeypatch.setattr(phase4_map, "OUT_DIR", tmp_path / "data" / "phase4")
    monkeypatch.setattr(phase4_map, "STAGE_DIR", tmp_path / ".phase4_staging")
    monkeypatch.setattr(phase4_map, "PREVIOUS_DIR", tmp_path / ".phase4_previous")
    monkeypatch.setattr(phase4_map, "WIDE_DEM_PATH", tmp_path / "data" / "everest_wide.tif")
    monkeypatch.setattr(phase4_map, "FIG_DIR", tmp_path / "figures")
    monkeypatch.setattr(phase4_map, "PHASE3_MARGIN_PX", MARGIN_PX)
    monkeypatch.setattr(phase4_map, "SHRINK_PX", SHRINK)
    monkeypatch.setattr(phase4_map, "plot_hours_to_summit", fake_png)
    monkeypatch.setattr(phase4_map, "plot_arrival_sides", fake_png)


def run_synthetic(monkeypatch, tmp_path, phase3_hours_delta=0.0, open_shortcut_outside_window=False,
                  base_offset_m=0.0, site_at_edge=False, nepal_rc=None, write=True, alt_offsets=None,
                  expanded="default"):
    """alt_offsets: {site name: m}; that site's published altitude is its pixel's height plus m.
    expanded: run()'s expanded map; "default" is synthetic_expanded()."""
    install(monkeypatch, tmp_path)
    wide, base = synthetic_maps(base_offset_m)
    overrides = {}
    if open_shortcut_outside_window:
        overrides["Nepal Base Camp"] = NEPAL_EAST
    if nepal_rc is not None:
        overrides["Nepal Base Camp"] = nepal_rc
    if site_at_edge:
        overrides["Tibet Base Camp"] = (0, 100)               # on the outermost ring
    sites = synthetic_sites(wide, overrides)
    pix = dict(SITES, **overrides)
    for s in sites:
        if alt_offsets and s.name in alt_offsets:
            s.published_alt_m = float(wide.z[pix[s.name]]) + alt_offsets[s.name]
    start = tuple(np.subtract(overrides.get("Nepal Base Camp", NEPAL_WEST), (BASE_ROW0, -PAD)))
    summit = tuple(np.subtract(SUMMIT, (BASE_ROW0, -PAD)))
    phase3 = fastest_route(base, start, summit, 64, margin_m=MARGIN_PX * RES).search_cost_h
    if isinstance(expanded, str):
        expanded = synthetic_expanded()
    return phase4_map.run(wide, base, [], sites, phase3_hours=phase3 + phase3_hours_delta, write=write,
                          expanded=expanded)


def snapshot(d):
    return {p.relative_to(d): p.read_bytes() for p in Path(d).rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    """One clean synthetic run, published into its own directory: (directory, run's output).
    Shared by the tests that only read it (a run takes several seconds)."""
    d = tmp_path_factory.mktemp("phase4_published")
    with pytest.MonkeyPatch.context() as mp:
        out = run_synthetic(mp, d)
    return d, out


# ---------------------------------------------------------------- tests ----

def test_clean_run_publishes_every_output(published):
    tmp_path, out = published
    assert out["failures"] == []
    for n in ("hours.tif", "corridor.tif", "edge_limited.tif", "steep_share.tif", "next.npy",
              "results.csv", "results.md"):
        assert (tmp_path / "data" / "phase4" / n).is_file()
    assert len(out["corridors"].bearings_deg) == 3
    assert (tmp_path / "data" / "everest_wide.tif").is_file()
    assert all((tmp_path / "figures" / n).is_file() for n in phase4_map.FIGURES)
    assert not (tmp_path / ".phase4_staging").exists()
    assert not out["phase3"]["finding"] and out["lines"][2].startswith("- PASS")
    assert out["lines"][0].startswith("# Phase 4") and out["lines"][1] == ""
    md = (tmp_path / "data" / "phase4" / "results.md").read_text(encoding="utf-8").splitlines()
    assert md == out["lines"]
    assert [s["name"] for s in out["sites"]] == list(SITES)


def test_published_rasters_round_trip(published):
    tmp_path, out = published
    d = tmp_path / "data" / "phase4"
    f = out["field64"]
    with rasterio.open(d / "hours.tif") as ds:
        assert ds.dtypes[0] == "float64" and ds.crs.to_string() == "EPSG:32645"
        assert ds.transform == rasterio.transform.from_origin(X0, Y0, RES, RES)
        assert np.array_equal(ds.read(1), f.hours)
    for name, dtype, want in (("corridor.tif", "int16", out["corridors"].label),
                              ("edge_limited.tif", "uint8", out["edge_mask"].astype(np.uint8)),
                              ("steep_share.tif", "float32", out["steep"])):
        with rasterio.open(d / name) as ds:
            assert ds.dtypes[0] == dtype
            assert np.array_equal(ds.read(1), want, equal_nan=True)
    nxt = np.load(d / "next.npy")
    assert nxt.dtype == np.int32 and np.array_equal(nxt, f.next_idx)
    rows = (d / "results.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "name,lat,lon,row,col,hours,corridor,length_km,steep_share,edge_limited"
    assert len(rows) == 1 + len(SITES)


def test_inf_hours_round_trip(tmp_path, make_dem):
    dem = make_dem(np.zeros((3, 4)))
    hours = np.array([[0.0, 1.5, np.inf, 2.0]] * 3)
    phase4_map.write_geotiff(tmp_path / "h.tif", hours, "float64", dem)
    with rasterio.open(tmp_path / "h.tif") as ds:
        assert np.array_equal(ds.read(1), hours)


def test_phase3_mismatch_fails_and_writes_nothing(monkeypatch, tmp_path):
    out = run_synthetic(monkeypatch, tmp_path, phase3_hours_delta=1e-3)
    assert any("Phase 3" in f for f in out["failures"]) and not (tmp_path / "data" / "phase4").exists()
    assert not (tmp_path / "data").exists() and not (tmp_path / "figures").exists()


def test_a_faster_full_map_route_is_a_finding_not_a_failure(monkeypatch, tmp_path):
    out = run_synthetic(monkeypatch, tmp_path, open_shortcut_outside_window=True)
    assert out["phase3"]["finding"] and out["failures"] == []
    assert out["lines"][2].startswith("**Finding:")
    p3 = out["phase3"]
    assert p3["full_h"] < p3["window_h"] - 1.0                  # the cliff against a ramp
    assert p3["full_leaves_window"]
    for v in (p3["window_h"], p3["full_h"], p3["window_km"], p3["full_km"]):
        assert f"{v:.2f}" in out["lines"][2] or f"{v:.6f}" in out["lines"][2]


def test_overlap_difference_fails(monkeypatch, tmp_path):
    out = run_synthetic(monkeypatch, tmp_path, base_offset_m=0.002)
    assert any("overlap" in f for f in out["failures"])
    assert not (tmp_path / "data").exists()


def test_edge_limited_base_camp_fails(monkeypatch, tmp_path):
    out = run_synthetic(monkeypatch, tmp_path, site_at_edge=True)
    assert any("edge-limited" in f and "Tibet Base Camp" in f for f in out["failures"])
    assert not (tmp_path / "data").exists()


def test_a_phase3_window_off_the_wide_grid_fails(monkeypatch, tmp_path):
    out = run_synthetic(monkeypatch, tmp_path, nepal_rc=NEPAL_OFF_WINDOW)
    assert any("Phase 3" in f and "off the wide grid" in f for f in out["failures"])
    assert math.isnan(out["phase3"]["window_h"])


def test_route_from_off_the_map_raises(monkeypatch, published):              # Review Focus 1
    install(monkeypatch, published[0])
    with pytest.raises(ValueError, match="outside") as e:
        phase4_map.route_from(10.0, 10.0)
    assert "10.0" in str(e.value)


def test_route_from_the_summit_is_one_vertex(monkeypatch, published):        # Review Focus 2
    install(monkeypatch, published[0])
    r = phase4_map.route_from(*summit_latlon_of_synthetic())
    assert len(r.x) == 1 and r.search_cost_h == 0.0


def test_route_from_a_site_matches_the_field(monkeypatch, published, capsys):
    install(monkeypatch, published[0])
    out = published[1]
    wide = synthetic_maps()[0]
    r = phase4_map.route_from(*latlon(wide, NEPAL_WEST))
    assert r.search_cost_h == out["field64"].hours[NEPAL_WEST]
    assert (r.x[0], r.y[0]) == (wide.x[NEPAL_WEST[1]], wide.y[NEPAL_WEST[0]])
    assert (r.x[-1], r.y[-1]) == (wide.x[SUMMIT[1]], wide.y[SUMMIT[0]])
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        phase4_map.main(["--from", *map(str, latlon(wide, NEPAL_WEST))])
    assert e.value.code == 0
    text = capsys.readouterr().out
    label = phase4_map.corridor_name(out["corridors"].label[NEPAL_WEST])
    assert f"{r.search_cost_h:.2f} h" in text and label in text and "steep share" in text


def test_rerun_after_failure_keeps_the_previous_outputs(monkeypatch, tmp_path, published):  # Review Focus 5
    shutil.copytree(published[0], tmp_path, dirs_exist_ok=True)     # a published clean run
    before = snapshot(tmp_path)
    out = run_synthetic(monkeypatch, tmp_path, phase3_hours_delta=1e-3)
    assert out["failures"]
    assert snapshot(tmp_path) == before          # outputs, previous run and figures all unchanged


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_figures_render_on_the_synthetic_run(published, tmp_path):
    """The real plotters (not the stand-ins) on the synthetic run: two non-empty PNGs, the
    arrival-sides legend has one entry per corridor plus "direct" and "summit area", and the
    hours legend carries both base camps' times."""
    import matplotlib.pyplot as plt
    import phase4_figures
    wide, out = synthetic_maps()[0], published[1]
    for plot, name in ((phase4_figures.plot_hours_to_summit, "hours.png"),
                       (phase4_figures.plot_arrival_sides, "sides.png")):
        plot(wide, out, tmp_path / name)
        data = (tmp_path / name).read_bytes()
        assert data[:8] == PNG_MAGIC and len(data) > 10_000

    fig = phase4_figures.arrival_sides_figure(wide, out)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    plt.close(fig)
    bearings = out["corridors"].bearings_deg
    assert len(bearings) == 3 and len(labels) == 3 + 2
    assert labels[3:] == ["direct", "summit area"]
    for i, b in enumerate(bearings):
        assert f"{b:.0f}°" in labels[i] and f"{(out['corridors'].label == i).mean():.1%}" in labels[i]

    fig = phase4_figures.hours_to_summit_figure(wide, out)
    text = " | ".join(t.get_text() for t in fig.axes[0].get_legend().get_texts())
    plt.close(fig)
    for name in ("Nepal Base Camp", "Tibet Base Camp"):
        s = next(s for s in out["sites"] if s["name"] == name)
        assert f"{name}: {s['hours']:.2f} h" in text

    # the inset draws the route from every other named site, from the saved tree
    fig = phase4_figures.hours_to_summit_figure(wide, out)
    (inset,) = fig.axes[0].child_axes
    labels = [t.get_text() for t in inset.get_legend().get_texts()]
    lines = {l.get_label(): l for l in inset.get_lines()}
    plt.close(fig)
    others = [s for s in out["sites"] if s["name"] not in ("Nepal Base Camp", "Tibet Base Camp")]
    assert len(others) == 2 and len(labels) == len(others)
    for s in others:
        label = f"{s['name']}: {s['hours']:.2f} h, {s['length_km']:.1f} km"
        assert label in labels
        rows, cols = phase4_map.route_rc(out["field64"], s["rc"])
        x, y = lines[label].get_data()
        assert np.allclose(x, wide.x[cols] / 1000) and np.allclose(y, wide.y[rows] / 1000)


def test_corridor_names_go_to_the_nearest_bearing_within_15_deg(monkeypatch):
    monkeypatch.setattr(phase4_map, "CORRIDOR_NAMES", {36.2: "A face", 166.6: "B col", 355.0: "C ridge"})
    assert phase4_map.corridor_names([40.0, 150.0, 5.0]) == {0: "A face", 2: "C ridge"}   # 150: 16.6 deg off
    assert phase4_map.corridor_names([160.0, 170.0]) == {1: "B col"}                     # the nearer one only
    assert phase4_map.corridor_names([]) == {}
    assert phase4_map.corridor_name(0, {0: "A face"}) == "A face (corridor 0)"
    assert phase4_map.corridor_name(1, {0: "A face"}) == "corridor 1"
    assert phase4_map.corridor_name(-1, {0: "A face"}) == "direct"


def test_corridor_names_change_no_label_array(monkeypatch, tmp_path, capsys):
    """Names are labels only: the same run with and without names gives identical labels,
    bearings and corridor.tif data; the names reach results.md, the figure legend and --from."""
    import matplotlib.pyplot as plt
    import phase4_figures
    monkeypatch.setattr(phase4_map, "CORRIDOR_NAMES", {})
    bare = run_synthetic(monkeypatch, tmp_path / "bare", write=False)
    names = {30.0: "north-east ramp", 150.0: "south-east ramp", 270.0: "west ramp"}
    monkeypatch.setattr(phase4_map, "CORRIDOR_NAMES", names)
    named = run_synthetic(monkeypatch, tmp_path / "named")
    assert bare["corridor_names"] == {} and sorted(named["corridor_names"].values()) == sorted(names.values())
    assert np.array_equal(named["corridors"].label, bare["corridors"].label)
    assert named["corridors"].bearings_deg == bare["corridors"].bearings_deg
    with rasterio.open(tmp_path / "named" / "data" / "phase4" / "corridor.tif") as ds:
        assert np.array_equal(ds.read(1), bare["corridors"].label)
    md = (tmp_path / "named" / "data" / "phase4" / "results.md").read_text(encoding="utf-8")
    assert all(n in md for n in names.values()) and not any(n in "\n".join(bare["lines"]) for n in names.values())

    fig = phase4_figures.arrival_sides_figure(synthetic_maps()[0], named)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    plt.close(fig)
    assert all(named["corridor_names"][i] in labels[i] for i in range(3))

    wide = synthetic_maps()[0]
    label = int(named["corridors"].label[NEPAL_WEST])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        phase4_map.main(["--from", *map(str, latlon(wide, NEPAL_WEST))])
    assert phase4_map.corridor_name(label, named["corridor_names"]) in capsys.readouterr().out


def test_a_pending_backup_is_recovered(monkeypatch, tmp_path):             # Review Focus 5
    install(monkeypatch, tmp_path)
    pending = tmp_path / ".phase4_previous.new" / "phase4"
    pending.mkdir(parents=True)
    (pending / "results.md").write_text("the run an interrupted publish replaced")
    (pending.parent / ".publish").mkdir()                                   # it had committed
    (pending.parent / ".publish" / "COMMITTED").write_text("committed")
    phase4_map.recover_pending_backup()
    assert not (tmp_path / ".phase4_previous.new").exists()
    assert (tmp_path / ".phase4_previous" / "phase4" / "results.md").read_text() ==         "the run an interrupted publish replaced"


def test_results_explain_the_final_approach(published):
    tmp_path, out = published
    md = (tmp_path / "data" / "phase4" / "results.md").read_text(encoding="utf-8")
    assert "### Final approach" in md
    assert "describes only the route's final approach" in md and "the valley the route starts in" in md
    for name in phase4_map.BASE_CAMPS:
        s = next(s for s in out["sites"] if s["name"] == name)
        line = next(l for l in md.splitlines() if l.startswith(f"- {name}: "))
        assert phase4_map.corridor_name(s["corridor"], out["corridor_names"]) in line
        assert f"route {s['length_km']:.2f} km" in line and "northernmost row is" in line
        assert "before its last entry into the circle" in line
    tibet = next(l for l in md.splitlines() if l.startswith("- Tibet Base Camp: "))
    assert "starts 0.85 km north of the summit" in tibet and "passes 0.43-0.85 km north of it" in tibet
    assert "from 500 m to 2 km from the summit (outside the circle)" in tibet
    assert "its last sampled vertex outside the circle" in tibet and "within 2 km" not in tibet


def test_approach_describes_where_a_route_runs():
    z = np.arange(100.0).reshape(10, 10)
    # summit (5, 5), 100 m pixels, 150 m circle: start 4 px west and 2 px north, pass 1 px north, enter
    a = phase4_map.approach([3, 3, 4, 4, 5], [1, 3, 3, 4, 5], z, (5, 5), 100.0, 150.0, near_m=300.0)
    assert (a["start_dx_km"], a["start_dy_km"], a["start_m"]) == (-0.4, 0.2, 31.0)
    assert a["north_km"] == 0.2 and a["south_km"] == 0.0
    assert a["entry"]["m"] == 43.0 and a["entry"]["dy_km"] == 0.1 and a["entry"]["dx_km"] == -0.2
    assert a["near_dy_km"] == (0.1, 0.2)                      # (3, 3) at 283 m and (4, 3) at 224 m
    t = phase4_map.approach_sentence(a, near_m=300.0)
    assert t.startswith("starts 0.40 km west and 0.20 km north of the summit at 31 m")
    assert "passes 0.10-0.20 km north of it" in t and "is at 43 m and bearing" in t
    assert "from 150 m to 300 m from the summit" in t and "last sampled vertex outside the circle" in t
    inside = phase4_map.approach([5], [5], z, (5, 5), 100.0, 150.0)
    assert inside["entry"] is None and phase4_map.approach_sentence(inside).endswith("inside the circle.")


def test_thin_margin_line():
    ag = dict(time_share=0.993794, n_compared=1_000_000, n_time_ok=993_794, worst_rel=0.03686)
    line = phase4_map.thin_margin_line(ag)
    assert line.startswith("- **Thin margin:**") and "0.3794 pp above its 99% minimum" in line
    assert "3794 pixels of 1000000" in line and "fails once 3795 more" in line and "3.686%" in line
    assert phase4_map.thin_margin_line(dict(ag, time_share=1.0, n_time_ok=1_000_000)) is None
    assert phase4_map.thin_margin_line(dict(ag, time_share=math.nan)) is None
    below = phase4_map.thin_margin_line(dict(ag, time_share=0.985, n_time_ok=985_000))
    assert "0.5000 pp below its 99% minimum: 5000 pixels of 1000000 short" in below


def test_thin_margin_line_follows_the_run(published):
    out = published[1]
    want = out["agreement"]["time_share"] - phase4_map.TIME_SHARE_MIN < 0.01
    assert any(l.startswith("- **Thin margin:**") for l in out["lines"]) == want


def test_a_site_200_m_off_its_dem_height_fails_and_writes_nothing(monkeypatch, tmp_path):
    out = run_synthetic(monkeypatch, tmp_path, alt_offsets={"Camp 1": 200.0, "Tibet Base Camp": 20.0,
                                                            "South Summit": 200.0})
    assert [f for f in out["failures"] if "DEM heights" in f] == out["failures"] and len(out["failures"]) == 1
    f = out["failures"][0]
    assert "within 150 m" in f and "FAILED: Camp 1" in f and "Tibet" not in f.split("FAILED")[1]
    assert "qualified: South Summit" in f                    # raw check fails, the 110 m allowance passes
    assert "3 sites with a published altitude: 1 raw pass (" in f and "1 qualified, 1 failed" in f
    assert "raw difference -200 m" in f
    assert not (tmp_path / "data").exists() and not (tmp_path / "figures").exists()


def test_sites_within_150_m_pass(monkeypatch, tmp_path):
    out = run_synthetic(monkeypatch, tmp_path, write=False,
                        alt_offsets={"Camp 1": 149.0, "Tibet Base Camp": -149.0})
    assert out["failures"] == []
    assert any(l.startswith("- PASS sites' DEM heights within 150 m: 2 sites with a published altitude: "
                            "2 raw passes (") and "0 qualified, 0 failed" in l for l in out["lines"])


def test_a_corridor_name_that_matches_nothing_warns(monkeypatch, capsys):
    monkeypatch.setattr(phase4_map, "CORRIDOR_NAMES", {36.2: "A face", 40.0: "A2", 250.0: "nowhere"})
    assert phase4_map.corridor_names([39.0, 150.0]) == {0: "A2"}
    err = capsys.readouterr().out
    assert "warning: corridor name 'nowhere' (250 deg): no corridor within 15 deg" in err
    assert "warning: corridor name 'A face' (36.2 deg): corridor 0 keeps a nearer name" in err
    monkeypatch.setattr(phase4_map, "CORRIDOR_NAMES", {36.2: "A face"})
    assert phase4_map.corridor_names([36.0, 250.0]) == {0: "A face"}
    assert "warning" not in capsys.readouterr().out


# ---- review fixes 2026-11-25 ---------------------------------------------------------------

def test_an_uncommitted_pending_backup_is_put_back(monkeypatch, tmp_path):
    """A publish killed while moving the old files out: they go back, previous is untouched."""
    install(monkeypatch, tmp_path)
    live = tmp_path / "data" / "phase4"
    live.mkdir(parents=True)
    (live / "results.csv").write_text("old csv")                           # not yet moved out
    pending = tmp_path / ".phase4_previous.new" / "phase4"
    pending.mkdir(parents=True)
    (pending / "results.md").write_text("old md")                         # already moved out
    prev = tmp_path / ".phase4_previous" / "phase4"
    prev.mkdir(parents=True)
    (prev / "results.md").write_text("older md")
    phase4_map.recover_pending_backup()
    assert (live / "results.md").read_text() == "old md" and (live / "results.csv").read_text() == "old csv"
    assert (prev / "results.md").read_text() == "older md"
    assert not (tmp_path / ".phase4_previous.new").exists()


def _p3_case(window_h, full_h, leaves):
    """_phase3_full on a 3-pixel tree: start (0, 0) -> (0, 1) -> target (0, 2); the window holds
    all three pixels, or (leaves) only the first two."""
    f = TimeField(np.array([[full_h, 0.5, 0.0]]), np.array([[1, 2, -1]], dtype=np.int32), (0, 2), 64, 10.0)
    p3 = dict(phase3_hours=2.0, start_wide=(0, 0), window_wide=(0, 1, 0, 2 if leaves else 3),
              window_h=window_h, window_km=0.02, full_h=math.nan, full_km=math.nan, finding=False,
              full_leaves_window=None)
    checks, failures = [], []
    phase4_map._phase3_full(p3, f, checks, failures)
    return p3, checks, failures


def test_the_whole_map_finding_uses_the_measured_window_time():
    # the review's case: reference 2 h, window 1.999991 h, whole map 1.999989 h, route inside
    p3, checks, failures = _p3_case(1.999991, 1.999989, leaves=False)
    assert not p3["finding"] and failures == [] and checks[0][1]
    p3, _, failures = _p3_case(1.9, 1.8, leaves=True)                       # a real saving outside
    assert p3["finding"] and failures == []
    p3, _, failures = _p3_case(1.9, 1.8, leaves=False)                      # faster, yet inside: impossible
    assert not p3["finding"] and len(failures) == 1 and "stays inside the window" in failures[0]
    p3, _, failures = _p3_case(1.9, 1.9 + 1e-3, leaves=True)                # whole map slower: impossible
    assert not p3["finding"] and len(failures) == 1 and "slower than the window" in failures[0]
    p3, checks, failures = _p3_case(math.nan, 1.8, leaves=True)             # window failed elsewhere
    assert not p3["finding"] and failures == [] and checks == []


def test_from_marks_an_edge_limited_point_and_not_an_interior_one(monkeypatch, published, capsys):
    install(monkeypatch, published[0])
    out, wide = published[1], synthetic_maps()[0]
    flagged = (0, 100)                                                      # on the outermost ring
    assert out["edge_mask"][flagged] and np.isfinite(out["field64"].hours[flagged])
    assert not out["edge_mask"][NEPAL_WEST]
    for rc, want in ((NEPAL_WEST, False), (flagged, True)):
        capsys.readouterr()
        with pytest.raises(SystemExit) as e:
            phase4_map.main(["--from", *map(str, latlon(wide, rc))])
        assert e.value.code == 0
        assert (phase4_map.EDGE_LABEL in capsys.readouterr().out) == want


def test_from_rejects_an_impossible_latitude_briefly(capsys):
    with pytest.raises(SystemExit) as e:
        phase4_map.main(["--from", "91", "86.85"])
    assert e.value.code == 1
    text = capsys.readouterr().out.strip()
    assert text.startswith("error: (91.0, 86.85) is not a latitude and longitude") and "\n" not in text
    with pytest.raises(ValueError, match="not a latitude"):
        phase4_map.route_from(28.0, 181.0)


def test_peak_memory_is_sampled_after_the_figures(monkeypatch, tmp_path):
    figs = tmp_path / ".phase4_staging" / "figures"
    monkeypatch.setattr(phase4_map, "peak_memory_gb",
                        lambda: 2.5 if figs.is_dir() and len(list(figs.iterdir())) == 2 else 0.5)
    out = run_synthetic(monkeypatch, tmp_path)
    md = (tmp_path / "data" / "phase4" / "results.md").read_text(encoding="utf-8")
    line = next(l for l in md.splitlines() if l.startswith("- peak memory:"))
    assert line.startswith("- peak memory: 2.50 GB") and "after every output and figure was staged" in line
    assert line in out["lines"] and out["peak_gb"] == 2.5


def test_a_broken_output_stream_after_the_commit_is_not_reported_as_nothing_published(
        monkeypatch, tmp_path, capsys):
    def broken(*a, **k):
        raise BrokenPipeError("stdout closed")
    monkeypatch.setattr(publishing, "print", broken, raising=False)      # every message publish prints
    out = run_synthetic(monkeypatch, tmp_path)
    assert out["failures"] == []
    assert (tmp_path / "data" / "phase4" / "results.md").is_file()          # committed and live
    assert not (tmp_path / ".phase4_previous.new").exists()
    assert "nothing published" not in capsys.readouterr().out


# ---- the expansion test (option A) ----------------------------------------------------------

def test_the_expansion_test_runs_and_is_reported(published):
    tmp_path, out = published
    ex = out["expansion"]
    assert ex["shape"] == (N + 2 * EXP, N + 2 * EXP) and ex["offset"] == (EXP, EXP) and ex["overlap_m"] == 0.0
    md = (tmp_path / "data" / "phase4" / "results.md").read_text(encoding="utf-8")
    assert "- PASS expansion test:" in md and "- expansion test: the map enlarged to" in md
    assert "D, the reach observed in the shrink test" in md and "how far edge effects reach" not in md


def test_the_expansion_keeps_the_wide_heights_on_the_shared_pixels(monkeypatch, tmp_path, published):
    """Wrong heights in the overlap are overwritten: same changed pixels and mask as the clean run."""
    out = run_synthetic(monkeypatch, tmp_path, write=False, expanded=synthetic_expanded(overlap_offset_m=50.0))
    assert out["failures"] == [] and out["expansion"]["overlap_m"] == 50.0
    assert out["expansion"]["n_changed"] == published[1]["expansion"]["n_changed"]
    assert np.array_equal(out["edge_mask"], published[1]["edge_mask"])


def test_a_missing_or_too_small_expanded_map_fails_and_writes_nothing(monkeypatch, tmp_path):
    out = run_synthetic(monkeypatch, tmp_path / "none", expanded=None)
    assert any(f.startswith("expansion test: no expanded map") for f in out["failures"])
    small = synthetic_expanded()[0]
    small = DEM(z=small.z[:-EXP - 1, :], transform=small.transform, crs=small.crs)    # misses the south rows
    out = run_synthetic(monkeypatch, tmp_path / "small", expanded=(small, []))
    assert any("cannot hold the wide map" in f for f in out["failures"])
    out = run_synthetic(monkeypatch, tmp_path / "failed", expanded=(synthetic_expanded()[0], ["no missing pixels"]))
    assert any(f.startswith("expanded DEM build") for f in out["failures"])
    assert not any((tmp_path / d / "data").exists() for d in ("none", "small", "failed"))


def test_pixels_faster_on_the_expanded_map_become_edge_limited(monkeypatch, tmp_path):
    """Make the expansion change pixels by stubbing its result: they join the mask, and a base
    camp among them fails the run."""
    import field_checks
    real = field_checks.expansion_changed

    def fake(full, expanded, off):
        m = real(full, expanded, off)
        m[SITES["Tibet Base Camp"]] = True
        m[50, 50] = True
        return m
    monkeypatch.setattr(phase4_map, "expansion_changed", fake)
    out = run_synthetic(monkeypatch, tmp_path)
    assert out["edge_mask"][50, 50] and out["edge_mask"][SITES["Tibet Base Camp"]]
    assert any("Tibet Base Camp" in f and "edge-limited" in f for f in out["failures"])
    assert not (tmp_path / "data").exists()
