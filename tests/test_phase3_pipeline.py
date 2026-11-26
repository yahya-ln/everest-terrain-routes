"""Slow end-to-end test of the Phase 3 pipeline on the real DEM (writes nothing).

Excluded from phase3_route.main()'s pre-run with -k "not pipeline".
"""
import phase3_route
from terrain import load_dem


def test_pipeline_on_real_dem_makes_consistent_decisions():
    out = phase3_route.run(load_dem(), write=False)
    assert out["failures"] == []
    assert out["converged"] is True
    w, inc, st = out["winner"], out["incumbent"], out["stats"]
    assert w == inc or st[w].time_h < st[inc].time_h * (1 - out["band"])
    assert 0.0 <= out["comparison"]["corridor_share"] <= 1.0
    assert out["comparison"]["real_time_h"] > 0
