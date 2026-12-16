"""Building features from open Hessen data (HVBG, dl-zero-de/2.0):
  - ALKIS NAS (Bestandsdatenausgabe Grundriss): date the current building record started (`beginnt`) and its reason (`anlass`)
  - 3D building model LoD2: roof type, roof pitch, height, ridge-eaves difference, number of building parts
Neither dataset has a construction year. The features go into the stage-2 model.

usage: python he3d_features.py <alkis_buildings.parquet> <lod2_attrs.parquet> <stage1.parquet> <out.parquet>
(alkis_buildings.parquet / lod2_attrs.parquet: tools/alkis_parse.py and tools/lod2_parse.py in this repo)
"""
import sys
import geopandas as gpd
import numpy as np
import pandas as pd

alk, lod, st1, out = sys.argv[1:5]
A = gpd.read_parquet(alk)
A = A[A.geometry.notna()].to_crs(25832)
L = pd.read_parquet(lod)
b = gpd.read_parquet(st1, columns=["id", "geometry"]).to_crs(25832)
ov = gpd.overlay(b, A[["gml_id", "beginnt", "anlass_code", "geometry"]], how="intersection", keep_geom_type=True)
ov["a"] = ov.area
ov = ov.sort_values("a").drop_duplicates("id", keep="last")
fa = b.set_index("id").area
ov = ov[ov.a.values > 0.5 * fa.reindex(ov.id).values]
f = pd.DataFrame({"id": ov.id.values, "gml_id": ov.gml_id.values})
f["alkis_begin_year"] = pd.to_datetime(ov.beginnt.values, utc=True).year + pd.to_datetime(ov.beginnt.values, utc=True).dayofyear / 366
f["alkis_anlass"] = pd.to_numeric(ov.anlass_code.values, errors="coerce")
L = L.drop_duplicates("oid").set_index("oid")
f["lod2_rooftype"] = pd.to_numeric(L.roofType.reindex(f.gml_id).values, errors="coerce")
f["lod2_pitch"] = L.pitch.reindex(f.gml_id).values
f["lod2_height"] = L.height.reindex(f.gml_id).values
f["lod2_roof_h"] = (L.ridge - L.eaves).reindex(f.gml_id).values
f["lod2_parts"] = L.n_parts.reindex(f.gml_id).values
f.drop(columns="gml_id").to_parquet(out)
print("buildings:", len(b), "matched to ALKIS:", len(f), "with LoD2:", int(f.lod2_rooftype.notna().sum()))
