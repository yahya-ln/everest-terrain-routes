"""Slow end-to-end test of the Phase 4 pipeline on the real maps (writes nothing).

Builds the wide map (about a minute) and runs every check: three whole-map
searches, the Phase 3 window search, steep shares and the judge, several
minutes in all. Excluded from phase4_map.main()'s pre-run with -k "not pipeline".
"""
import phase3_route
import phase4_map
from phase4_sites import named_sites
from terrain import load_dem
from wide_dem import build_expanded_dem, build_wide_dem


def test_pipeline_phase4_on_the_real_map():
    wide, failed = build_wide_dem()
    base = load_dem()
    out = phase4_map.run(wide, base, failed, named_sites(), write=False, expanded=build_expanded_dem())
    assert out["failures"] == []
    assert abs(out["phase3"]["window_h"] - 6.752325) <= 1e-5
    assert out["phase3"]["start_base"] == phase3_route.endpoints(base)[0]
    assert out["peak_gb"] is None or out["peak_gb"] > 0
    ex = out["expansion"]
    assert ex["shape"] is not None and ex["n_changed"] >= ex["n_added"] >= 0


def test_pipeline_from_marks_the_reviewers_edge_point(capsys):
    """--from on the published map: the review's north-west point is edge-limited, Nepal Base Camp
    is not (reads the published files only)."""
    import pytest
    for (lat, lon), want in (((28.24946376, 86.75037039), True), ((28.0026, 86.8528), False)):
        capsys.readouterr()
        with pytest.raises(SystemExit) as e:
            phase4_map.main(["--from", str(lat), str(lon)])
        assert e.value.code == 0
        text = capsys.readouterr().out
        assert "h to the summit" in text and (phase4_map.EDGE_LABEL in text) == want, text
