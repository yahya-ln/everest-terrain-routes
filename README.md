# Everest by terrain alone

How fast could you walk up Everest if only the shape of the ground mattered, and how far is that from the way climbers actually go?

![Hours to the summit from every point of the map](figures/phase4_hours_to_summit.png)

This project builds the Everest massif from real 30 m satellite elevation data, finds the fastest walking route from Base Camp to the summit under Tobler's hiking function, compares it with the real South Col route, and then maps the walking time to the summit from every one of about three million points around the mountain.

## Findings

- **Terrain alone says 6.76 h from Base Camp to the summit.** The real South Col route, timed by the same model, takes 10.66 h: 58% longer.
- **The two routes mostly disagree.** Only 30% of the fastest route lies within 250 m of the real one.
- **The fastest route cheats in a way the model can't see.** 13.9% of its length crosses ground steeper than 45°, against 2.6% for the real route. Tobler's function only sees the grade in the direction of travel, so a traverse across a steep face counts as easy walking. The gap between the two routes measures what the model leaves out: icefall, crevasses, technical climbing, altitude.
- **The textbook method loses clearly.** A least-cost path on an 8-neighbour grid with a direction-blind cost (`skimage.graph.route_through_array`) takes 9.46 h, 40% slower than the 64-heading search.
- **Most of the mountain arrives from the north.** Labelling every point by how its fastest route makes its final approach, 62.6% of the map arrives over the north flank of the Northeast Ridge and 37.0% up the Southeast Ridge from the South Col. That includes the Nepal base camp: its fastest line makes the final approach from the north-east side of the summit, not up the Southeast Ridge that the real route climbs.

![Arrival corridors](figures/phase4_arrival_sides.png)

## How the results are checked

Every phase computes in memory, runs its checks, and writes nothing unless all of them pass.

- **An independent judge.** Every route is re-timed by `route_judge.py`, which shares no code with the search: it resamples the route at 1 m steps on a bilinear surface. 1,008 sampled routes from the Phase 4 map agree with the search to within 0.3%.
- **Selection rules fixed before the results.** The search grid's number of headings is increased until two sizes agree, and a challenger (an 8-heading grid, the textbook method) replaces the pick only if it is more than 1% faster. No parameter was chosen by comparing with the real route.
- **Grid effects measured.** On the Phase 4 map, 48 and 64 headings give times within 1% on 99.4% of the points and the same arrival corridor on 98.3%.
- **Map edge effects measured.** The time field is rerun on a map shrunk by 2 km and on a map enlarged on every side. Every point whose time moves by more than 1% (4.46% of the map) is marked as edge-limited and hatched on the figure.
- **Data checks.** The elevation grid matches the raw tiles, seams included, and named sites sit within 150 m of their published altitudes (with a stated allowance for sharp summits, which 30 m data reads low).
- **Crash-safe publishing.** Outputs are replaced as one unit, and a run killed at any point is finished or rolled back by the next one.
- **Tests.** 181 tests (`python -m pytest`), including end-to-end runs on the real maps.

## Limits

- The speed model is Tobler's hiking function on bare terrain. Altitude, oxygen, snow and ice, crevasses, ropes, weather and rest are all left out, so the times are not predictions of real climbing times and the routes are not climbable as drawn.
- The elevation data is a surface model on a 25 m grid. It reads about 110 m low at sharp summits and cannot see ridges, steps or seracs smaller than a few pixels.
- No model time has been checked against real elapsed times.

## Running it

Python 3.12, about 2 GB of RAM for Phase 4.

```
pip install -r requirements.txt
```

Download the four Copernicus GLO-30 tiles into `data/raw/` (free, no account):

```
for t in N27_00_E086_00 N28_00_E086_00 N27_00_E087_00 N28_00_E087_00; do
  curl -o data/raw/Copernicus_DSM_COG_10_${t}_DEM.tif \
    https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_${t}_DEM/Copernicus_DSM_COG_10_${t}_DEM.tif
done
```

Then run the phases in order. Phases 3 and 4 run the test suite before computing anything.

```
python phase1_terrain.py      # data/everest.tif, hillshade and contour figures
python phase2_3d.py --save    # 3D screenshots (without --save: interactive window)
python phase3_route.py        # fastest route vs the South Col route: data/routes/
python phase4_map.py          # hours-to-summit map: data/phase4/
python phase4_map.py --from 28.0026 86.8528   # route and time from any point
```

Each phase writes a `results.md` with every check and measurement (`data/routes/results.md`, `data/phase4/results.md`).

## Files

| file | role |
|---|---|
| `terrain.py`, `phase1_terrain.py` | build and check the elevation grid (UTM 45N, 25 m) |
| `phase2_3d.py` | 3D view; drapes routes exactly on the displayed surface |
| `route_search.py`, `time_field.py` | Dijkstra with 8 to 64 headings; backward time field (numba) |
| `route_judge.py` | the independent judge |
| `route_compare.py`, `route_baseline_pdf.py` | route comparison and selection rule; the textbook baseline |
| `real_route.py`, `tools/check_osm_extraction.py` | the mapped South Col route and a check of its extraction from OpenStreetMap |
| `wide_dem.py`, `field_analysis.py`, `field_checks.py` | the enlarged map, arrival corridors, edge and heading checks |
| `phase3_*.py`, `phase4_*.py` | the pipelines and figures |
| `publishing.py` | crash-safe publishing of outputs |

## Data and credits

- Elevation: Copernicus DEM GLO-30, © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved.
- Mapped South Col route and the Tibet base camp location: © OpenStreetMap contributors, available under the [Open Database License](https://opendatacommons.org/licenses/odbl/). `data/routes/south_col_waypoints.csv` and `data/routes/mapped_south_col.csv` contain OpenStreetMap data and are under the ODbL, not the code licence.
- Camp altitudes and positions: the peer-reviewed sources named in the `source` column of `data/routes/south_col_waypoints.csv`.
- Walking speed: W. Tobler (1993), *Three presentations on geographical analysis and modeling*, NCGIA Technical Report 93-1.

## Licence

Code: MIT (see `LICENSE`). Data: see above.
