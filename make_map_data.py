"""Pack the building dataset into compact files for the web map (map/index.html).

Usage: python make_map_data.py <frankfurt_buildings_age.parquet> <out_dir>

Writes <out_dir>/buildings.gz.b64.txt (gzip + base64 of typed arrays, little endian), <out_dir>/meta.json (array offsets, origin)
and <out_dir>/addr.json (one address string or "" per building).
Coordinates: EPSG:25832, quantised to 0.5 m relative to the south-west corner, outlines simplified by 0.5 m.
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
cols = ["addr", "type", "year", "year_source", "age_class", "age_class_basis", "age_class_p", "age_from", "age_to",
        "hist1953_says", "geometry"]
b = gpd.read_parquet(SRC)
b = b[[c for c in cols + ["ruin1953_p"] if c in b.columns]].to_crs("EPSG:25832").reset_index(drop=True)
N = len(b)

basis = b.age_class_basis.fillna("none")
kind = np.zeros(N, np.uint8)                      # 0 none, 1 exact year, 2 known century, 3 estimated, 4 inherited, 5 estate period
kind[basis.str.startswith("known_year").values & b.year.notna().values] = 1
kind[basis.str.startswith("known_year").values & b.year.isna().values] = 2
kind[(basis == "estimated:zensus_cell+model").values] = 3
kind[(basis == "inherited:nearest_main_building").values] = 4
kind[basis.str.startswith("estate").values] = 5

lo = b.age_from.astype(float).values
hi = b.age_to.astype(float).values
yr = b.year.astype(float).values
# display year: exact year, else middle of the interval; open lower end ("before 1860" / "before 1919")
open_lo = np.isnan(lo) & ~np.isnan(hi)
disp = np.where(~np.isnan(yr), yr, (lo + hi) / 2)
disp = np.where(open_lo & (hi <= 1859), 1840, disp)
disp = np.where(open_lo & (hi > 1859), 1895, disp)
disp = np.where(kind == 0, 0, disp)
disp = np.nan_to_num(disp, nan=0).round().astype(np.uint16)
lo16 = np.where(np.isnan(lo), 0, lo).astype(np.uint16)
hi16 = np.where(np.isnan(hi), 0, hi).astype(np.uint16)
p8 = np.where(b.age_class_p.isna(), 255, (b.age_class_p.fillna(0) * 100).round()).astype(np.uint8)
flags = np.zeros(N, np.uint8)  # bit0 non-residential, bit1 before_1953 photo, bit2 after_1953, bit3 ruin 1953 (p>=0.7)
flags |= (b["type"] != "residential").values.astype(np.uint8)
flags |= (b.hist1953_says == "built_before_1953").values.astype(np.uint8) << 1
flags |= (b.hist1953_says == "built_after_1953").values.astype(np.uint8) << 2
if "ruin1953_p" in b.columns:
    flags |= (b.ruin1953_p.fillna(0) >= 0.7).values.astype(np.uint8) << 3
src_names = ["", "osm", "wikipedia_list", "wikipedia_article", "wikidata", "denkmal_llm", "denkmal_text"]
src = b.year_source.map({s: i for i, s in enumerate(src_names)}).fillna(0).astype(np.uint8).values

minx, miny, maxx, maxy = b.total_bounds
x0, y0 = np.floor(minx) - 1, np.floor(miny) - 1
part_b, part_n, coords = [], [], []
for i, g in enumerate(b.geometry.values):
    g = g.simplify(0.5, preserve_topology=False) if g is not None else None
    if g is None or g.is_empty:
        g = b.geometry.values[i]
    for p in getattr(g, "geoms", [g]):
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        c = np.asarray(p.exterior.coords)[:-1]
        if len(c) < 3:
            continue
        q = np.round((c - [x0, y0]) * 2).astype(np.int64)
        q = q[np.r_[True, np.any(np.diff(q, axis=0) != 0, axis=1)]]
        if len(q) < 3 or len(q) > 65535:
            continue
        part_b.append(i); part_n.append(len(q)); coords.append(q)
coords = np.concatenate(coords).astype(np.uint16).ravel()
arrays = {"coords": coords, "part_b": np.array(part_b, np.uint32), "part_n": np.array(part_n, np.uint16),
          "disp": disp, "lo": lo16, "hi": hi16, "kind": kind, "p": p8, "flags": flags, "src": src}
meta = {"n": N, "parts": len(part_b), "x0": float(x0), "y0": float(y0), "res": 0.5,
        "w": float((maxx - x0) * 2), "h": float((maxy - y0) * 2), "src_names": src_names, "arrays": {}}
off = 0
import base64, gzip, io
f = io.BytesIO()
if True:
    for name, a in arrays.items():       # 4-byte aligned blocks
        pad = (-off) % 4
        f.write(b"\0" * pad); off += pad
        meta["arrays"][name] = {"offset": off, "length": int(a.size), "type": a.dtype.name}
        f.write(a.tobytes()); off += a.nbytes
(OUT / "buildings.gz.b64.txt").write_bytes(base64.b64encode(gzip.compress(f.getvalue(), 9)))
json.dump(meta, open(OUT / "meta.json", "w"))
json.dump(b.addr.fillna("").tolist(), open(OUT / "addr.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(json.dumps({k: v for k, v in meta.items() if k != "arrays"}), "bytes", off)
