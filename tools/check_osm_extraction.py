"""Rebuild the mapped South Col track from OpenStreetMap and compare it with
data/routes/south_col_waypoints.csv (network; writes nothing).

Recipe (real_route.py's docstring): relation 17822898 version 11, its five
member ways chained end to end into one line, oriented to end at the summit
node 164979149; vertices 0-26 dropped, vertices 27-609 are the CSV's track
rows in order, vertex 610 is the Summit row.

The OSM API serves past relation versions but only current ways and nodes, so
the check is exact only while no member way or node has been edited since
relation v11; the script says so if one has.

    python tools/check_osm_extraction.py
"""
import csv
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "routes" / "south_col_waypoints.csv"
API = "https://api.openstreetmap.org/api/0.6"
RELATION, VERSION, SUMMIT_NODE, FIRST_KEPT = "17822898", "11", "164979149", 27


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "route-extraction-check/1.0"})
    return ET.fromstring(urllib.request.urlopen(req, timeout=60).read())


def chain(way_ids, ways):
    """Join ways end to end (each may need flipping) into one vertex list."""
    seq = list(ways[way_ids[0]])
    for wid in way_ids[1:]:
        w = ways[wid]
        for cand in (seq, seq[::-1]):            # the first way's direction is unknown
            if cand[-1] in (w[0], w[-1]):
                seq = cand + (w[1:] if cand[-1] == w[0] else w[::-1][1:])
                break
        else:
            sys.exit(f"way {wid} does not join the line")
    return seq if seq[-1] == SUMMIT_NODE else seq[::-1]


def main():
    rel = get(f"{API}/relation/{RELATION}/{VERSION}").find("relation")
    full = get(f"{API}/relation/{RELATION}/full")
    nodes = {n.get("id"): (float(n.get("lat")), float(n.get("lon")), n.get("timestamp"))
             for n in full.findall("node")}
    ways = {w.get("id"): ([nd.get("ref") for nd in w.findall("nd")], w.get("timestamp"))
            for w in full.findall("way")}
    members = [m.get("ref") for m in rel.findall("member") if m.get("type") == "way"]
    late = [k for k, v in ways.items() if v[1] > rel.get("timestamp")]
    late += [k for k, v in nodes.items() if v[2] > rel.get("timestamp")]
    missing = [m for m in members if m not in ways]
    if late or missing:
        sys.exit(f"cannot rebuild v{VERSION} from current data: edited since {rel.get('timestamp')}: "
                 f"{late}; members no longer in the relation: {missing}")
    seq = chain(members, {k: v[0] for k, v in ways.items()})

    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    track = [r for r in rows if r["name"] == "track"]
    ids = [r["source"].rsplit("node ", 1)[1].split()[0] for r in track]
    summit = next(r for r in rows if r["name"] == "Summit")
    checks = {
        f"{len(seq)} source vertices (expected 611)": len(seq) == 611,
        f"track rows = source vertices {FIRST_KEPT}-{len(seq) - 2}, in order":
            ids == seq[FIRST_KEPT:-1],
        "track coordinates equal the nodes'":
            all((float(r["lat"]), float(r["lon"])) == nodes[i][:2] for r, i in zip(track, ids)),
        f"last source vertex is the summit node {SUMMIT_NODE}, = the Summit row":
            seq[-1] == SUMMIT_NODE
            and (float(summit["lat"]), float(summit["lon"])) == nodes[SUMMIT_NODE][:2],
    }
    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
