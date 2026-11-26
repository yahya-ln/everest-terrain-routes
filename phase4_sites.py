"""Named sites for Phase 4: where hours-to-summit is reported.

Nepal Base Camp is Phase 3's start (terrain.BASE_CAMP). The Tibet (north) Base
Camp is OpenStreetMap node 11956009447 v10 (changeset 188233980, 2026-08-30),
read from https://api.openstreetmap.org/api/0.6/node/11956009447: lat
28.1365307, lon 86.8554744, tags ele=5200, name:en='Everest Base Camp',
tourism=camp_site, note 'exclusively for climbers of Mount Everest'. The other
Everest Base Camp node, 11956009454 (28.1940284, 86.8261083, no ele), is the
tourist camp and was not used. Coordinate and altitude are the record's own.
The remaining sites are Phase 3's named waypoints (real_route.load_waypoints).
"""
from dataclasses import dataclass

from real_route import load_waypoints
from terrain import BASE_CAMP


@dataclass
class Site:
    name: str
    lat: float
    lon: float
    published_alt_m: float | None
    source: str


NEPAL_BC = Site("Nepal Base Camp", *BASE_CAMP, None, "Phase 3 start (terrain.BASE_CAMP)")
TIBET_BC = Site(
    "Tibet Base Camp", 28.1365307, 86.8554744, 5200.0,
    "OpenStreetMap node 11956009447 v10 'Everest Base Camp' (climbers' camp) ele=5200 "
    "https://www.openstreetmap.org/node/11956009447",
)

_EXCLUDED = {"Base Camp", "Summit", "track"}


def named_sites() -> list[Site]:
    """Nepal BC, Tibet BC, then Phase 3's named waypoints except Base Camp and Summit, in CSV order."""
    rest = [Site(w.name, w.lat, w.lon, w.published_alt_m, w.source)
            for w in load_waypoints() if w.name not in _EXCLUDED]
    return [NEPAL_BC, TIBET_BC, *rest]
