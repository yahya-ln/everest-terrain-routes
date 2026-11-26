# Phase 4: hours to the summit from every pixel of the wide map

- PASS wide DEM build: no failed checks
- PASS overlap: max |wide - base| 0.0000 m on the shared pixels (limit 0.001 m); base pixel (0, 0) is wide pixel (664, -2)
- PASS sites on the wide map: all 8 inside
- PASS sites' DEM heights within 150 m: 7 sites with a published altitude: 6 raw passes (DEM within 150 m of the published altitude), 1 qualified, 0 failed; qualified: South Summit (DEM 8571 m vs published 8749 m, raw difference -178 m; within 150 m only after the 110 m sharp-summit allowance)
- PASS Phase 3 window: 6.752325 h from base pixel (431, 403) in Phase 3's window (wide rows 895:1356, cols 201:888) vs Phase 3's 6.752325 h, |diff| 3.84e-07 h (limit 1e-05 h)
- PASS Phase 3 whole map vs window: whole map 6.752325 h vs window 6.752325 h from the same pixel, difference -2.66e-15 h: equal within 1e-05 h
- PASS reachable: 100.0000% of the pixels reach the summit
- PASS expanded DEM build: no failed checks
- PASS expansion test: 5682 pixels more than 1% faster on the expanded map, now edge-limited; 93 of them beyond the shrink test (up to 625 m from the edge)
- PASS Nepal Base Camp not edge-limited: pixel (1095, 401) is 10025 m from the map edge (D = 450 m); faster on the expanded map: no; edge-limited: no
- PASS Tibet Base Camp not edge-limited: pixel (501, 412) is 10300 m from the map edge (D = 450 m); faster on the expanded map: no; edge-limited: no
- PASS 48 vs 64 times: 99.3794% of 2921810 pixels within 1% (need >= 99%); worst 3.686%
- PASS 48 vs 64 corridors: 98.3281% of 2921810 pixels in the same corridor (need >= 95%)
- PASS judge: 1008 of 1008 routes agree (time within max(2%, 0.01 h), steep share within 1 pp)
- Phase 3 start, whole map: 6.752325 h (12.85 km); window route 12.85 km; finding: no

## Corridors

Each pixel is labelled by where its route last enters the 500 m circle around the summit. Names are the terrain feature each corridor's trunk climbs, judged from figures/phase4_arrival_sides.png and the DEM; they are labels only. Median hours leave out the edge-limited pixels.

| id | name | bearing (deg) | flow (px) | area share | median hours (not edge-limited) |
|---|---|---|---|---|---|
| 0 | north flank of the Northeast Ridge | 36.2 | 1915417 | 62.63% | 9.21 |
| 1 | Southeast Ridge from the South Col | 166.6 | 1130413 | 36.96% | 8.56 |
| -1 | direct |  |  | 0.37% | 3.38 |
| -2 | summit area |  |  | 0.04% | 0.47 |

### Final approach

A corridor describes only the route's final approach: where it last enters the 500 m circle around the summit. It says nothing about the valley the route starts in or the side of the mountain it climbs before that.

- Nepal Base Camp: north flank of the Northeast Ridge (corridor 0), route 12.85 km. It starts 7.15 km west and 1.50 km north of the summit at 5287 m; its northernmost row is 1.62 km north of the summit row and its southernmost 0.03 km south; from 500 m to 2 km from the summit (outside the circle) it passes 0.43-0.75 km north of it; its last sampled vertex outside the circle, before its last entry into the circle, is at 8450 m and bearing 33 deg (0.28 km east and 0.43 km north of the summit).
- Tibet Base Camp: north flank of the Northeast Ridge (corridor 0), route 23.00 km. It starts 6.88 km west and 16.35 km north of the summit at 5150 m; its northernmost row is 16.35 km north of the summit row and its southernmost 0.03 km south; from 500 m to 2 km from the summit (outside the circle) it passes 0.43-1.95 km north of it; its last sampled vertex outside the circle, before its last entry into the circle, is at 8475 m and bearing 36 deg (0.33 km east and 0.45 km north of the summit).

## Named sites

| site | lat | lon | pixel | hours | corridor | length (km) | steep share | edge-limited |
|---|---|---|---|---|---|---|---|---|
| Nepal Base Camp | 28.00260 | 86.85280 | (1095, 401) | 6.75 | north flank of the Northeast Ridge (corridor 0) | 12.85 | 13.9% | no |
| Tibet Base Camp | 28.13653 | 86.85547 | (501, 412) | 8.56 | north flank of the Northeast Ridge (corridor 0) | 23.00 | 23.7% | no |
| Camp 1 | 27.98710 | 86.87760 | (1163, 498) | 5.20 | direct | 10.06 | 20.6% | no |
| Camp 2 | 27.98100 | 86.90230 | (1190, 595) | 4.34 | Southeast Ridge from the South Col (corridor 1) | 7.85 | 11.8% | no |
| Camp 3 | 27.96889 | 86.91781 | (1244, 656) | 3.18 | Southeast Ridge from the South Col (corridor 1) | 5.83 | 4.1% | no |
| Camp 4 | 27.97190 | 86.92950 | (1231, 702) | 1.77 | Southeast Ridge from the South Col (corridor 1) | 3.52 | 0.3% | no |
| Balcony | 27.98260 | 86.92920 | (1183, 701) | 0.81 | Southeast Ridge from the South Col (corridor 1) | 1.46 | 0.8% | no |
| South Summit | 27.98498 | 86.92540 | (1173, 686) | 0.32 | summit area | 0.58 | 0.0% | no |

## Measurements

- D, the reach observed in the shrink test (a rerun on the map shrunk by 80 px; the largest distance in from the shrunk edge at which a time moved by more than 1%): 450 m. It is not a bound on how far the edge can matter: see the expansion test.
- expansion test: the map enlarged to 27.80-28.27 N, 86.72-87.19 E (2080 x 1843 px; the wide grid at its row 89, column 118), the wide heights kept on every shared pixel (they differed there by at most 0.0005 m before), rerun with 64 headings to the same summit: 5682 pixels more than 1% faster (largest saving 5.96%, at (1902, 1493)); 93 of them were not edge-limited by the shrink test, up to 625 m in from the edge. All of them are now edge-limited. A larger map still could change more pixels.
- edge-limited share: 4.46% of the pixels (route touches the outermost ring, within D of the edge, or more than 1% faster on the expanded map)
- 48 vs 64 headings over 2921810 pixels not edge-limited: times within 1% at 99.3794% (worst 3.686%); same corridor at 98.3281%; 48-heading corridors at 36.1, 166.6 deg, matched {0: 0, 1: 1} (48 id: 64 id; one to one, closest first, within 11.46 deg = 100 m of arc on the circle); unmatched 48: none; unmatched 64: none; split (several 48 corridors in range of one 64): none
- **Thin margin:** the 48 vs 64 time share is 0.3794 pp above its 99% minimum: 11086 pixels of 2921810 (the check fails once 11087 more fall outside 1%); worst relative gap 3.686%
- judge, 1008 routes: |search - judged| / judged median 0.0853%, p99 0.2470%, max 0.2910%; steep share gap max 0.000 pp

## Fixed corridor parameters

- trunk flow threshold: 1% of the map's pixels (30582 px)
- circle radius: 500 m
- single-linkage distance along the circle: 100 m

## Run

- peak memory: 1.57 GB against the 3 GB target (peak working set of the whole process, sampled after every output and figure was staged, before publishing)
- run() time, excluding pre-run tests and DEM build: 214 s

These are modelled walking hours on terrain alone (Tobler's hiking function on the DEM): no weather, altitude, acclimatisation, rests, fixed ropes, crevasses or permits.
