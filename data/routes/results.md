# Phase 3: fastest route from Base Camp to the summit

- Start: the pixel containing Base Camp (28.0026° N, 86.8528° E), row 431, col 403, DEM 5287 m.
- End: the highest DEM pixel, row 491, col 689, 8736 m.
- Speed: Tobler v(s) = 6·exp(-3.5·|s + 0.05|) km/h on the signed grade in the direction of travel; no slope cap (except baseline A's 45°).
- Every time below is the independent judge's (1 m resampling, bilinear heights). All times are modelled walking times on terrain alone: no hazards, ropes, weather, altitude or rest.

**Qualified reference check:** South Summit reads 8571 m on the DEM against 8749 m published, raw difference -178 m, outside the ±150 m check (raw check FAILED); within the sharp-summit allowance, adjusted difference -68 m. The marker is not part of any timed route, so this changes no time.

## Convergence ladder

Search window: the endpoints' bounding box plus 5000 m. A pair agrees when the judged times are within the tie band and each route has >= 90% of its length within 250 m of the other.

| pair       | judged times (h) | share of a within 250 m of b | share of b within 250 m of a | agree |
|------------|------------------|------------------------------|------------------------------|-------|
| C16 vs C32 | 6.862 / 6.789    | 89.6%                        | 90.5%                        | no    |
| C32 vs C48 | 6.789 / 6.763    | 95.1%                        | 88.1%                        | no    |
| C48 vs C64 | 6.763 / 6.755    | 100.0%                       | 100.0%                       | yes   |

Converged: incumbent **C64** (the larger of the first agreeing pair).

## Tie band

C16 search cost 6.8618 h vs judged 6.8622 h: search-vs-judge gap **0.0060%** (limit 2%).
Band = 1% (gap below 0.5%) = **1.00%**.

## Window check

C64 rerun with a 8000 m margin (C64 @ 8000 m): judged 6.755 h vs 6.755 h; corridor shares 100.0% / 100.0%: **agree**. Window-edge hits: none (of C16, C32, C48, C64, B8, A, C64 @ 8000 m).

## Methods

| method             | judged time (h) | length (km) | ascent (m) | steepest 25 m grade along path (°) | length on terrain > 45° (%) | search cost (h) | note                                                                                                                                                   |
|--------------------|-----------------|-------------|------------|------------------------------------|-----------------------------|-----------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|
| C16                | 6.862           | 12.84       | 3455       | 26.6                               | 10.4                        | 6.862           | Dijkstra, 16 headings, directed Tobler edges                                                                                                           |
| C32                | 6.789           | 13.15       | 3456       | 25.5                               | 15.7                        | 6.786           | Dijkstra, 32 headings, directed Tobler edges                                                                                                           |
| C48                | 6.763           | 12.84       | 3453       | 24.0                               | 14.3                        | 6.760           | Dijkstra, 48 headings, directed Tobler edges                                                                                                           |
| C64                | 6.755           | 12.85       | 3452       | 23.8                               | 13.9                        | 6.752           | Dijkstra, 64 headings, directed Tobler edges; incumbent; WINNER                                                                                        |
| B8                 | 7.022           | 13.17       | 3458       | 31.8                               | 6.4                         | 7.022           | Dijkstra, 8 headings, directed Tobler edges                                                                                                            |
| A                  | 9.462           | 11.45       | 3454       | 46.5                               | 0.2                         | 10.214          | PDF method: route_through_array, uphill Tobler of the slope magnitude, >45° blocked                                                                    |
| Mapped (South Col) | 10.661          | 12.26       | 3462       | 49.1                               | 2.6                         | -               | mapped South Col route: OSM track traced from aggregated GPS activity, Base Camp sampling site -> Summit, straight lines in plan view between vertices |

Times: Tobler's speed uses the signed grade in the direction of travel on each judge step (<= 1 m). Two steepness summaries are reported beside them. *Along path*: the steepest grade sustained over any 25 m in the direction of travel. *Terrain > 45°*: the share of horizontal length crossing ground whose full slope (gradient magnitude of the same bilinear surface) exceeds 45°, whatever the direction of travel, sampled at the midpoint of every <= 1 m judge step and weighted by its length (a midpoint on a cell boundary uses the east/south cell). A traverse across a steep face scores a low along-path grade and a fast time; the second measure shows how much of each route does that.

## Winner: C64

Rule fixed in advance: the incumbent (C64) is challenged by B8 then A; a challenger replaces the pick only if its judged time is more than the 1.00% band lower.

- B8: 7.022 h is not below 6.687 h (= C64 6.755 h less 1.00%), C64 stays
- A: 9.462 h is not below 6.687 h (= C64 6.755 h less 1.00%), C64 stays

## Fastest (C64) vs the mapped South Col route

- Judged time: fastest 6.755 h, mapped 10.661 h; mapped - fastest = +3.906 h.
- Horizontal separation: mean 960 m (both directions), max 2402 m.
- Share of the fastest route's length within 250 m of the mapped route: **30.0%** (mapped route's within 250 m of the fastest: 27.3%). This shows the corridors differ; it does not say which omitted factors (icefall, crevasses, ropes, weather) explain the difference.
- Steep terrain crossed (> 45° full slope): fastest 13.9% of its length, mapped 2.6%. The fastest route's low along-path grade partly comes from traversing steep faces, which Tobler's model times as easy walking.
- Endpoints differ: the mapped route starts at the Base Camp snow-sampling site, 581 m from the search start pixel, and ends at the published summit, 113 m from the highest DEM pixel. The times above are for each route's own endpoints.
- Endpoint legs, straight lines timed by the same judge: search start -> Base Camp 581 m, 0.136 h; Summit -> search end 113 m, 0.060 h. These are in addition to the mapped route's own connector (below). Mapped route with both legs (like-for-like, same endpoints as the fastest route): 10.857 h; mapped + legs - fastest = +4.102 h.
- The camps and landmarks (Camp 1-4, Balcony, South Summit) are reference markers, not route vertices; their distances to the route are in the marker table below.

The fastest route starts outside the 250 m corridor of the mapped route, so the table below opens with a rejoin.

Where the fastest route leaves (split) and rejoins the mapped route's 250 m corridor:

| # | kind   | easting (m) | northing (m) | DEM height (m) |
|---|--------|-------------|--------------|----------------|
| 1 | rejoin | 485832      | 3097484      | 5299           |
| 2 | split  | 488138      | 3096512      | 6174           |
| 3 | rejoin | 492788      | 3096088      | 8679           |

## Mapped route: what it is

- Source: OpenStreetMap relation 17822898 'Everest South Col' v11, five member ways chained into one 611-vertex line traced from the Strava global heatmap (aggregated GPS activity). It is a reference corridor, not one expedition's trajectory, and carries no elapsed times.
- Extraction: source vertices 0-26 (in the camp area, before the Base Camp site's projection onto the line) dropped; vertices 27-609 kept as the 583 track rows; vertex 610 is the summit node 164979149, used as the Summit row. Each row's way and node are in south_col_waypoints.csv.
- Start: the Base Camp snow-sampling site (Napper et al. 2020, Table 1), off the line. The first segment, 241 m, is a straight connector to the mapped track, not part of the source; it takes 3.2 modelled minutes and is included in the mapped route's time. Last segment (last kept vertex -> Summit, a source segment): 5 m. Longest segment between track vertices: 207 m.
- Heights along it are the DEM's; between vertices it is a straight line in plan view.

## Mapped route: reference markers

DEM height (bilinear) vs published altitude; the check is ±150 m. For South Summit, Summit the DEM reads ~110 m low at sharp summits, so the gating check compares with published - 110 m; the raw check is reported too. A marker that fails only the raw check is *qualified*: shown here, but it does not block outputs (markers are not route vertices). 'Distance to route' is each marker's horizontal distance to the mapped polyline.

| marker       | published (m) | DEM (m) | raw diff (m) | raw ±150 m | allowance (m) | adjusted diff (m) | status    | distance to route (m) | note                                                                                           |
|--------------|---------------|---------|--------------|------------|---------------|-------------------|-----------|-----------------------|------------------------------------------------------------------------------------------------|
| Base Camp    | 5300          | 5314    | +14          | pass       | 0             | +14               | ok        | 0                     | snow-sampling site (Napper et al. 2020, Table 1), not a point on the track                     |
| Camp 1       | 6000          | 6042    | +42          | pass       | 0             | +42               | ok        | 101                   | snow-sampling site (Napper et al. 2020, Table 1)                                               |
| Camp 2       | 6464          | 6471    | +7           | pass       | 0             | +7                | ok        | 106                   |                                                                                                |
| Camp 3       | 7100          | 7079    | -21          | pass       | 0             | -21               | ok        | 18                    | mapped marker, elevation agreement only (OSM position tagged SRTM v3, another elevation model) |
| Camp 4       | 7945          | 7890    | -55          | pass       | 0             | -55               | ok        | 91                    |                                                                                                |
| Balcony      | 8430          | 8308    | -122         | pass       | 0             | -122              | ok        | 13                    |                                                                                                |
| South Summit | 8749          | 8571    | -178         | FAIL       | -110          | -68               | qualified | 37                    | mapped marker; the DEM shows no distinct South Summit along the track                          |
| Summit       | 8849          | 8712    | -136         | pass       | -110          | -26               | ok        | 0                     |                                                                                                |

## Mapped route: sources

- Napper et al. 2020 One Earth 3:621-630 doi:10.1016/j.oneear.2020.10.020 Table 1 snow sample 'Base Camp [1]' (altitude as tabulated)
- Napper et al. 2020 One Earth 3:621-630 doi:10.1016/j.oneear.2020.10.020 Table 1 snow samples 'Camp I [1]/[2]' (table altitude 6000; text gives 5943)
- Khadka et al. 2026 Earth Syst. Sci. Data 18:7253-7267 doi:10.5194/essd-18-7253-2026 Table 1 Camp II (CII) weather station
- OpenStreetMap node 5058632244 'Camp 3S' v18 ele=7100 (position tagged source:location=SRTM v3) https://www.openstreetmap.org/node/5058632244
- Khadka et al. 2026 Earth Syst. Sci. Data 18:7253-7267 doi:10.5194/essd-18-7253-2026 Table 1 South Col (SC) weather station at Camp 4
- Khadka et al. 2026 Earth Syst. Sci. Data 18:7253-7267 doi:10.5194/essd-18-7253-2026 Table 1 Balcony (BA) weather station
- OpenStreetMap node 1326607409 'South Summit' v27 ele=8749 wikidata Q21298740 https://www.openstreetmap.org/node/1326607409
- OpenStreetMap node 164979149 v42 ele=8848.86 (2020 Nepal-China survey) https://www.openstreetmap.org/node/164979149; ESSD Bishop Rock AWS at 27.98805 N 86.92521 E

