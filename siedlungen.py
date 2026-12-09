"""Step 5: planned housing estates (Siedlungen) with construction periods.

Periods: table of the dewiki article "Liste von Siedlungen in Frankfurt am Main" (fetched from the dump).
Boundaries: OSM polygons tagged landuse=residential or place=* whose name matches an estate name exactly
(after removing "Siedlung"/"Wohnsiedlung"). Only 6 of the 86 estates have such a polygon.

usage: python siedlungen.py <wiki_pages.jsonl> <osm_named.geojsonseq> <out.geojson>
"""
import json
import re
import sys

import geopandas as gpd
from shapely.geometry import shape

pages, osm, out = sys.argv[1:4]
P = {}
for line in open(pages, encoding="utf-8"):
    a = json.loads(line)
    P[a["title"]] = a["text"]
t = P["Liste von Siedlungen in Frankfurt am Main"]
tab = t[t.index('{| class="wikitable'):]
tab = tab[:tab.index("\n|}")]


def clean(s):
    s = re.sub(r"<ref[^>]*/>", "", s)
    return re.sub(r"<ref.*?</ref>", "", s, flags=re.S).strip()


est = {}
for r in tab.split("\n|-")[1:]:
    cells = [clean(c) for c in re.split(r"\n\|", "\n" + r.strip())[1:]]
    if len(cells) < 5:
        continue
    m = re.search(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", cells[1])
    name = (m.group(2) or m.group(1)) if m else cells[1]
    yrs = [int(y) for y in re.findall(r"(1[6-9]\d\d|20[0-2]\d)", cells[4])]
    if yrs and not re.search(r"(–|ab|seit)\s*$", cells[4]):
        est.setdefault(name, {"name": name, "period": cells[4], "y0": min(yrs), "y1": max(yrs)})  # first row wins


def norm(s):
    s = re.sub(r"\(.*?\)", "", s.lower())
    s = re.sub(r"(wohn)?siedlung|frankfurt-|viertel$", "", s)
    return re.sub(r"[^a-zäöüß]", "", s)


byname = {norm(k): v for k, v in est.items()}
rows = []
for line in open(osm, encoding="utf-8"):
    f = json.loads(line.lstrip("\x1e"))
    p = f["properties"]
    if "name" not in p or p.get("building") or not (p.get("landuse") == "residential" or p.get("place")):
        continue
    e = byname.get(norm(p["name"]))
    if e:
        rows.append({**e, "osm_name": p["name"], "geometry": shape(f["geometry"])})
g = gpd.GeoDataFrame(rows, crs="EPSG:4326").dissolve("name", aggfunc="first").reset_index()
g.to_file(out, driver="GeoJSON")
print(f"estates with period: {len(est)}, with OSM polygon: {len(g)}")
print(g[["name", "period", "y0", "y1", "osm_name"]].to_string())
