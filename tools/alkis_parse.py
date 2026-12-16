"""Stream ALKIS NAS XML (stdin) -> buildings table with dates. usage: unzip -p ... | python alkis_parse.py out.parquet"""
import sys, re
from collections import Counter
from lxml import etree
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import polygonize, unary_union
from shapely.geometry import LineString
A = "{http://www.adv-online.de/namespaces/adv/gid/7.1}"
G = "{http://www.opengis.net/gml/3.2}"
XL = "{http://www.w3.org/1999/xlink}"
rows = []; alltags = Counter(); n = 0
W = "{http://www.opengis.net/wfs/2.0}"
ctx = etree.iterparse(sys.stdin.buffer, events=("end",), huge_tree=True)
for _, el in ctx:
    par = el.getparent()
    if par is None or par.tag != W + "Insert":
        continue
    if el.tag != A + "AX_Gebaeude":
        el.clear()
        while el.getprevious() is not None:
            del par[0]
        continue
    n += 1
    tags = {c.tag.replace(A, "") for c in el.iter() if isinstance(c.tag, str) and c.tag.startswith(A)}
    alltags.update(tags)
    def txt(name):
        e = el.find(".//" + A + name); return e.text if e is not None else None
    an = el.find(A + "anlass")
    her = el.find(".//" + A + "herkunft")
    her_codes = [x.get(XL + "title") or x.get(XL + "href") for x in el.iter(A + "erhebung")] if her is not None else []
    lines = []
    for pl in el.find(A + "position").iter(G + "posList"):
        c = np.array(pl.text.split(), float).reshape(-1, 2)
        lines.append(LineString(c))
    polys = list(polygonize(unary_union(lines))) if lines else []
    geom = unary_union(polys) if polys else None
    rows.append({"gml_id": el.get(G + "id"), "beginnt": txt("beginnt"),
                 "anlass": an.get(XL + "title") if an is not None else None,
                 "anlass_code": (an.get(XL + "href") or "").rsplit("/", 1)[-1] if an is not None else None,
                 "funktion": (el.find(A + "gebaeudefunktion").get(XL + "title") if el.find(A + "gebaeudefunktion") is not None and el.find(A + "gebaeudefunktion").get(XL + "title") else txt("gebaeudefunktion")),
                 "baujahr": txt("baujahr"), "geschosse": txt("anzahlDerOberirdischenGeschosse"),
                 "lage": txt("lageZurErdoberflaeche"), "name": txt("name"), "erhebung": "|".join(h for h in her_codes if h),
                 "geometry": geom})
    el.clear()
    while el.getprevious() is not None:
        del par[0]
    if n % 20000 == 0: print(n, flush=True)
print("buildings", n); print(alltags.most_common(60))
g = gpd.GeoDataFrame(rows, crs="EPSG:25832")
g.to_parquet(sys.argv[1])
