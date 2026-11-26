"""Fast checks of phase3_route's decision and writing logic (final review).

The expensive steps (fastest_route, the PDF baseline) are replaced by a
straight line between the endpoint pixels on a small synthetic DEM placed
around Base Camp, and the waypoints by synthetic ones, so a whole run()
takes about a second. These tests run in main()'s pre-run: no test name here
contains "pipeline".
"""
import math
from pathlib import Path

import numpy as np
import pytest
import rasterio.transform

import phase3_route
import route_baseline_pdf
from phase3_figures import dem_heights
from real_route import SUMMIT_DEFICIT_M, Waypoint, reference_digest
from route_judge import judge
from route_search import Route
from terrain import BASE_CAMP, DEM, ROOT, to_lonlat, to_utm

RES = 50.0
START_PX, END_PX = (20, 10), (20, 60)


def synthetic_dem():
    """40 x 80 px at 50 m with Base Camp at pixel (20, 10) and a dome peaking at (20, 60)."""
    bx, by = to_utm(BASE_CAMP[1], BASE_CAMP[0])
    x0 = math.floor(bx[0] / RES) * RES - 10 * RES          # Base Camp inside pixel (20, 10)
    y0 = math.ceil(by[0] / RES) * RES + 20 * RES
    r, c = np.mgrid[0:40, 0:80]
    z = 5000.0 + 2000.0 * np.exp(-((r - 20) ** 2 + (c - 60) ** 2) / (2 * 15.0 ** 2))
    dem = DEM(z=z, transform=rasterio.transform.from_origin(x0, y0, RES, RES), crs="EPSG:32645")
    assert phase3_route.endpoints(dem) == (START_PX, END_PX)
    return dem


def synthetic_waypoints(dem):
    """Base Camp 500 m north of the start pixel (so the fastest route starts outside
    the real route's 250 m corridor), track along row 20, Camp 1 200 m off the
    track, Summit one pixel north of the highest pixel. Published altitudes are
    the DEM's (plus the sharp-summit allowance), so validation passes."""
    def wp(name, r, c, named=True):
        lon, lat = to_lonlat(dem.x[c], dem.y[r])
        x, y = to_utm(lon, lat)
        alt = None
        if named:
            alt = float(dem_heights(dem, x, y)[0]) + (SUMMIT_DEFICIT_M if name == "Summit" else 0.0)
        return Waypoint(name, float(lat[0]), float(lon[0]), alt, "synthetic")
    return ([wp("Base Camp", 10, 10)] + [wp("track", 20, c, False) for c in range(20, 57, 4)]
            + [wp("Camp 1", 24, 30), wp("Summit", 19, 60)])


def install_stubs(monkeypatch, tmp_path, edge_hit=False, c16_cost=None):
    """Stub the searches and waypoints; send every output path into tmp_path.
    Returns a dict of call counters for the writers and plotters."""
    def straight(dem, start_rc, end_rc):
        (r0, c0), (r1, c1) = start_rc, end_rc
        return np.array([dem.x[c0], dem.x[c1]]), np.array([dem.y[r0], dem.y[r1]])

    def fake_fastest_route(dem, start_rc, end_rc, n_dirs, margin_m=5000.0, name=None):
        x, y = straight(dem, start_rc, end_rc)
        cost = judge(dem, x, y).time_h
        if n_dirs == 16 and c16_cost is not None:
            cost = c16_cost
        return Route(name or ("B8" if n_dirs == 8 else f"C{n_dirs}"), x, y, cost, edge_hit)

    def fake_pdf_route(dem, start_rc, end_rc, margin_m=5000.0):
        x, y = straight(dem, start_rc, end_rc)
        return Route("A", x, y, 1.05 * judge(dem, x, y).time_h, False, note="stub A")

    monkeypatch.setattr(phase3_route, "fastest_route", fake_fastest_route)
    monkeypatch.setattr(route_baseline_pdf, "pdf_route", fake_pdf_route)
    monkeypatch.setattr(phase3_route, "load_waypoints", lambda: synthetic_waypoints(synthetic_dem()))
    monkeypatch.setattr(phase3_route, "MAPPED_ROUTE_SHA256",           # freeze the synthetic reference
                        reference_digest(synthetic_waypoints(synthetic_dem())))
    monkeypatch.setattr(phase3_route, "ROUTES_DIR", tmp_path / "data" / "routes")
    monkeypatch.setattr(phase3_route, "FIG_DIR", tmp_path / "figures")
    monkeypatch.setattr(phase3_route, "STAGE_DIR", tmp_path / ".phase3_staging")
    monkeypatch.setattr(phase3_route, "PREVIOUS_DIR", tmp_path / ".phase3_previous")

    def fake_png(*a, **k):                           # never render in tests: write a stand-in
        next(v for v in a if isinstance(v, Path)).write_text("png")

    calls = {}
    def spy(name, real=None):
        def f(*a, **k):
            calls[name] = calls.get(name, 0) + 1
            if real is not None:
                return real(*a, **k)
        monkeypatch.setattr(phase3_route, name, f)
    for name in ("plot_routes_map", "plot_routes_3d", "plot_profile"):
        spy(name, fake_png)
    for name in ("write_outputs", "write_route_csv", "write_results_csv", "publish"):
        spy(name, getattr(phase3_route, name))       # record, then do the real thing
    return calls


def seed_stale_outputs(tmp_path):
    """The pipeline's own previous outputs, plus files it must never touch."""
    routes, figs = tmp_path / "data" / "routes", tmp_path / "figures"
    routes.mkdir(parents=True)
    figs.mkdir()
    own = [routes / f"{s}.csv" for s in ("A", "B8", "C16", "C32", "C48", "C64", "mapped_south_col",
                                         "real_south_col")]
    own += [routes / "results.csv", routes / "results.md"]
    own += [figs / n for n in ("phase3_routes_map.png", "phase3_routes_3d.png", "phase3_profile.png")]
    keep = [routes / "south_col_waypoints.csv", routes / "notes.txt", routes / "C128.csv",
            figs / "phase1_hillshade.png", figs / "phase3_extra.png"]
    for p in own + keep:
        p.write_text("stale")
    return own, keep


def snapshot(tmp_path):
    return {p: p.read_text() for p in tmp_path.rglob("*") if p.is_file()}


# ---------------------------------------------------------------- tests ----

def test_window_edge_hit_is_a_failure(make_dem):
    dem = make_dem(np.zeros((10, 10)))
    route = Route("C16", np.array([dem.x[1], dem.x[8]]), np.array([dem.y[5]] * 2), 1.0, True)
    failures = []
    phase3_route.check_search_route(dem, route, (5, 1), (5, 8), failures)
    assert len(failures) == 1 and "search-window edge" in failures[0]


def test_a_failed_check_writes_nothing(monkeypatch, tmp_path):            # final review Minor 6
    calls = install_stubs(monkeypatch, tmp_path, edge_hit=True)
    seed_stale_outputs(tmp_path)
    before = snapshot(tmp_path)
    out = phase3_route.run(synthetic_dem())
    assert any("search-window edge" in f for f in out["failures"])
    assert out["winner"] is None and out["comparison"] is None   # a rejected search names no winner
    assert calls == {}                     # no writer, plotter or clean-up was called
    assert snapshot(tmp_path) == before    # nothing created, removed or changed


def test_a_non_finite_search_gap_is_a_failure(monkeypatch, tmp_path):     # final review Important 2
    calls = install_stubs(monkeypatch, tmp_path, c16_cost=float("nan"))
    out = phase3_route.run(synthetic_dem())
    assert any(f.startswith("C16: search cost") and "not finite" in f for f in out["failures"])
    assert out["band"] == 0.01             # a NaN gap does not make a NaN tie band
    assert calls == {} and not (tmp_path / "data").exists()


def test_a_clean_run_replaces_the_previous_outputs(monkeypatch, tmp_path):  # final review Minor 9
    calls = install_stubs(monkeypatch, tmp_path)
    own, keep = seed_stale_outputs(tmp_path)
    out = phase3_route.run(synthetic_dem())
    assert out["failures"] == []
    assert calls["write_outputs"] == 1 and calls["publish"] == 1
    assert out["incumbent"] == "C32"       # C16 and C32 agree, so C48/C64 are never run
    routes, prev = tmp_path / "data" / "routes", tmp_path / ".phase3_previous"
    for s in ("C48", "C64", "real_south_col"):                        # not produced this run:
        assert not (routes / f"{s}.csv").exists()                     # gone from the outputs,
        assert (prev / "routes" / f"{s}.csv").read_text() == "stale"  # kept in the previous run
    for s in ("A", "B8", "C16", "C32", "mapped_south_col", "results"):
        assert (routes / f"{s}.csv").read_text() != "stale"
    assert (routes / "results.md").read_text() != "stale"
    assert all((tmp_path / "figures" / n).read_text() == "png" for n in phase3_route.FIGURES)
    assert all((prev / "figures" / n).read_text() == "stale" for n in phase3_route.FIGURES)
    assert all(p.read_text() == "stale" for p in keep)                # never touched
    assert not (tmp_path / ".phase3_staging").exists()


def _published(tmp_path):
    return {p: p.read_text() for d in ("data", "figures") for p in (tmp_path / d).rglob("*")
            if p.is_file()}


@pytest.mark.parametrize("where", ["first route CSV", "last figure", "publishing"])
def test_a_write_failure_keeps_the_previous_run(monkeypatch, tmp_path, where):  # review 2026-11-24
    install_stubs(monkeypatch, tmp_path)
    seed_stale_outputs(tmp_path)
    before = _published(tmp_path)

    def boom(*a, **k):
        raise OSError(f"injected failure: {where}")
    if where == "first route CSV":
        monkeypatch.setattr(phase3_route, "write_route_csv", boom)
    elif where == "last figure":
        monkeypatch.setattr(phase3_route, "plot_profile", boom)
    else:                                            # fail on the 3rd staged file moved into place
        real_replace, n = phase3_route.os.replace, {"staged": 0}

        def flaky(src, dst):
            if ".phase3_staging" in str(src):
                n["staged"] += 1
                if n["staged"] == 3:
                    raise OSError("injected failure: publishing")
            return real_replace(src, dst)
        monkeypatch.setattr(phase3_route.os, "replace", flaky)

    with pytest.raises(OSError, match="injected"):
        phase3_route.run(synthetic_dem())
    assert _published(tmp_path) == before           # every previous output intact, nothing added
    assert not (tmp_path / ".phase3_staging").exists()


def test_publish_moves_only_its_own_files(monkeypatch, tmp_path):
    monkeypatch.setattr(phase3_route, "ROUTES_DIR", tmp_path / "data" / "routes")
    monkeypatch.setattr(phase3_route, "FIG_DIR", tmp_path / "figures")
    monkeypatch.setattr(phase3_route, "PREVIOUS_DIR", tmp_path / ".phase3_previous")
    own, keep = seed_stale_outputs(tmp_path)
    new = tmp_path / "new.csv"
    new.write_text("new")
    phase3_route.publish({tmp_path / "data" / "routes" / "A.csv": new})
    assert (tmp_path / "data" / "routes" / "A.csv").read_text() == "new"
    assert not any(p.exists() for p in own if p.name != "A.csv")
    assert all(p.read_text() == "stale" for p in keep)
    assert len([p for p in (tmp_path / ".phase3_previous").rglob("*") if p.is_file()]) == len(own)
    phase3_route.publish({})               # a second publish replaces the previous generation
    assert [p.name for p in (tmp_path / ".phase3_previous").rglob("*") if p.is_file()] == ["A.csv"]


def test_a_run_that_does_not_converge_names_no_winner(monkeypatch, tmp_path, capsys):
    calls = install_stubs(monkeypatch, tmp_path)
    monkeypatch.setattr(phase3_route, "routes_agree", lambda *a, **k: False)
    out = phase3_route.run(synthetic_dem())
    assert not out["converged"] and out["winner"] is None and out["comparison"] is None
    assert any(f.startswith("not converged") for f in out["failures"])
    assert out["ladder"] == [(16, 32, False), (32, 48, False), (48, 64, False)]  # measured anyway
    text = capsys.readouterr().out
    assert "## No winner" in text and "WINNER" not in text and "## Winner" not in text
    assert "vs the mapped South Col route" not in text and "provisional incumbent" in text
    assert calls.get("write_outputs") is None


def test_a_missing_track_stops_the_run(monkeypatch, tmp_path):
    calls = install_stubs(monkeypatch, tmp_path)
    monkeypatch.setattr(phase3_route, "load_waypoints",
                        lambda: [w for w in synthetic_waypoints(synthetic_dem()) if w.name != "track"])
    with pytest.raises(ValueError, match="no track rows"):
        phase3_route.run(synthetic_dem())
    assert calls == {} and not (tmp_path / "data").exists()


def test_endpoint_legs_are_judged_and_reported(monkeypatch, tmp_path):     # final review Minor 5
    install_stubs(monkeypatch, tmp_path)
    out = phase3_route.run(synthetic_dem(), write=False)
    c = out["comparison"]
    assert c["start_leg_length_m"] == pytest.approx(500.0, abs=1e-3)   # Base Camp 10 px north of start
    assert c["end_leg_length_m"] == pytest.approx(50.0, abs=1e-3)      # Summit 1 px north of the top
    assert c["start_leg_time_h"] > 0 and c["end_leg_time_h"] > 0
    assert c["real_time_with_legs_h"] == pytest.approx(
        c["start_leg_time_h"] + c["real_time_h"] + c["end_leg_time_h"], rel=1e-12)
    assert c["time_diff_with_legs_h"] == pytest.approx(c["real_time_with_legs_h"] - c["winner_time_h"])
    for k in ("winner_time_h", "real_time_h", "time_diff_h", "corridor_share", "start_offset_m"):
        assert k in c                      # the existing keys are kept
    text = "\n".join(phase3_route.report_lines(synthetic_dem(), out))
    assert "search start -> Base Camp" in text and "Summit -> search end" in text
    assert "like-for-like" in text


def test_report_explains_outside_start_and_waypoint_offsets(monkeypatch, tmp_path):  # Minors 4, Imp. 1
    install_stubs(monkeypatch, tmp_path)
    out = phase3_route.run(synthetic_dem(), write=False)
    lines = phase3_route.report_lines(synthetic_dem(), out)
    text = "\n".join(lines)
    i = text.index("starts outside the 250 m corridor of the mapped route")
    assert i < text.index("| 1 | rejoin")          # said before the split table opens with a rejoin
    assert "ends outside" not in text
    assert "reference markers, not route vertices" in text
    row = next(l for l in lines if l.startswith("| Camp 1 "))
    assert "| 200 " in row                           # 4 px x 50 m off the track
    assert out["waypoint_offsets"]["Base Camp"] == pytest.approx(0.0, abs=1e-6)


def test_main_runs_the_tests_by_absolute_path_and_reports_the_exit_code(monkeypatch, capsys):  # Minor 3
    seen = []
    monkeypatch.setattr(phase3_route.pytest, "main", lambda args: seen.append(args) or 3)
    monkeypatch.setattr(phase3_route, "run", lambda dem: pytest.fail("run() after failed tests"))
    with pytest.raises(SystemExit) as e:
        phase3_route.main()
    assert e.value.code == 1
    assert seen[0][1] == str(ROOT / "tests")
    assert "exit code 3" in capsys.readouterr().out


# ---- follow-up review 2026-11-24 ----

def test_a_reordered_reference_is_a_failure(monkeypatch, tmp_path):
    calls = install_stubs(monkeypatch, tmp_path)
    wps = synthetic_waypoints(synthetic_dem())
    i = next(k for k, w in enumerate(wps) if w.name == "track") + 3
    wps[i], wps[i + 1] = wps[i + 1], wps[i]          # two adjacent interior track rows swapped
    monkeypatch.setattr(phase3_route, "load_waypoints", lambda: wps)
    out = phase3_route.run(synthetic_dem())
    assert any("reference integrity" in f for f in out["failures"])
    assert out["winner"] is not None                  # the search itself is fine ...
    assert calls == {}                                # ... but nothing is written


def test_a_failed_window_check_names_no_winner(monkeypatch, tmp_path, capsys):
    calls = install_stubs(monkeypatch, tmp_path)
    real = phase3_route.routes_agree
    n = {"calls": 0}

    def agree_except_window(a, b, *args, **kw):      # the ladder agrees; only the window disagrees
        n["calls"] += 1
        return False if "@" in b.name else real(a, b, *args, **kw)
    monkeypatch.setattr(phase3_route, "routes_agree", agree_except_window)
    out = phase3_route.run(synthetic_dem())
    assert out["converged"] and out["incumbent"] == "C32"
    assert [f for f in out["failures"] if f.startswith("window check")]
    assert out["winner"] is None and out["comparison"] is None
    assert out["stats"]["C32"].time_h > 0 and out["stats"]["B8"].time_h > 0   # measurements kept
    text = capsys.readouterr().out
    assert "## No winner" in text and "## Winner" not in text and "WINNER" not in text
    assert "vs the mapped South Col route" not in text
    assert calls.get("write_outputs") is None


def _reject_rotation(monkeypatch):
    """os.replace fails when the pending backup is renamed to PREVIOUS_DIR."""
    real_replace = phase3_route.os.replace

    def f(src, dst):
        if str(src).endswith(".phase3_previous.new") and str(dst).endswith(".phase3_previous"):
            raise OSError("injected failure: backup rotation")
        return real_replace(src, dst)
    monkeypatch.setattr(phase3_route.os, "replace", f)
    return real_replace


def test_a_failed_backup_rotation_after_commit_is_reported_and_recovered(monkeypatch, tmp_path,
                                                                          capsys):
    install_stubs(monkeypatch, tmp_path)
    own, keep = seed_stale_outputs(tmp_path)
    real_replace = _reject_rotation(monkeypatch)
    out = phase3_route.run(synthetic_dem())             # no exception: the new run is committed
    assert out["failures"] == []
    routes, pending = tmp_path / "data" / "routes", tmp_path / ".phase3_previous.new"
    assert (routes / "C16.csv").read_text() != "stale"   # new run live
    assert (pending / "routes" / "C16.csv").read_text() == "stale"   # old run safe, pending
    text = capsys.readouterr().out
    assert "WARNING: the new run is published" in text and "nothing published" not in text

    monkeypatch.setattr(phase3_route.os, "replace", real_replace)    # retry
    first_run = {p.name: p.read_text() for p in routes.glob("*.csv")
                 if p.stem in (*phase3_route.ROUTE_STEMS, "results")}       # the pipeline's own
    phase3_route.run(synthetic_dem())
    assert "recovered the pending backup" in capsys.readouterr().out
    assert not pending.exists()
    prev = tmp_path / ".phase3_previous" / "routes"
    assert {p.name: p.read_text() for p in prev.glob("*.csv") if p.name in first_run} == first_run


def test_recover_pending_backup_keeps_the_replaced_run(monkeypatch, tmp_path):
    monkeypatch.setattr(phase3_route, "PREVIOUS_DIR", tmp_path / ".phase3_previous")
    (tmp_path / ".phase3_previous" / "routes").mkdir(parents=True)
    (tmp_path / ".phase3_previous" / "routes" / "A.csv").write_text("older")
    (tmp_path / ".phase3_previous.new" / "routes").mkdir(parents=True)
    (tmp_path / ".phase3_previous.new" / "routes" / "A.csv").write_text("replaced")
    (tmp_path / ".phase3_previous.new" / ".publish").mkdir()                  # a committed publish
    (tmp_path / ".phase3_previous.new" / ".publish" / "COMMITTED").write_text("committed")
    phase3_route.recover_pending_backup()
    assert (tmp_path / ".phase3_previous" / "routes" / "A.csv").read_text() == "replaced"
    assert not (tmp_path / ".phase3_previous.new").exists()
    phase3_route.recover_pending_backup()                # nothing pending: no-op


def test_a_failed_rollback_is_not_reported_as_unchanged(monkeypatch, tmp_path, capsys):
    install_stubs(monkeypatch, tmp_path)
    seed_stale_outputs(tmp_path)
    real_replace, n = phase3_route.os.replace, {"staged": 0}

    def f(src, dst):
        if ".phase3_staging" in str(src):
            n["staged"] += 1
            if n["staged"] == 3:
                raise OSError("injected failure: publishing")
        if ".phase3_previous.new" in str(src):          # and putting the old files back fails
            raise OSError("injected failure: rollback")
        return real_replace(src, dst)
    monkeypatch.setattr(phase3_route.os, "replace", f)
    with pytest.raises(phase3_route.RollbackFailed, match="may be incomplete"):
        phase3_route.run(synthetic_dem())
    assert "nothing published" not in capsys.readouterr().out
    assert (tmp_path / ".phase3_previous.new").exists()  # kept for recovery, not deleted


def test_report_tables_have_no_split_cells(monkeypatch, tmp_path):
    install_stubs(monkeypatch, tmp_path)
    monkeypatch.setattr(route_baseline_pdf, "pdf_route", lambda dem, s, e, margin_m=5000.0: Route(
        "A", *[np.array(v) for v in zip(*[(dem.x[s[1]], dem.y[s[0]]), (dem.x[e[1]], dem.y[e[0]])])],
        1.0, False, note="a note with |pipes|"))
    out = phase3_route.run(synthetic_dem(), write=False)
    lines = phase3_route.report_lines(synthetic_dem(), out)
    i = lines.index("## Methods") + 2
    header = lines[i].replace("\\|", "").count("|")
    for row in lines[i:lines.index("", i)]:
        assert row.replace("\\|", "").count("|") == header, row
