"""LoD2 CityGML (Hessen) -> table of building attributes keyed by ALKIS OID. usage: lod2_parse.py <dir with *.zip> out.parquet"""
import sys, glob, zipfile, io
from lxml import etree
import pandas as pd
B = "{http://www.opengis.net/citygml/building/1.0}"; GEN = "{http://www.opengis.net/citygml/generics/1.0}"; CORE = "{http://www.opengis.net/citygml/1.0}"
G = "{http://www.opengis.net/gml}"
rows = []
for z in sorted(glob.glob(sys.argv[1] + "/*-LoD2.zip")):
    with zipfile.ZipFile(z) as zf:
        name = [n for n in zf.namelist() if n.endswith(".gml")][0]
        with zf.open(name) as f:
            for _, com in etree.iterparse(f, events=("end",), tag=CORE + "cityObjectMember", huge_tree=True):
                el = com.find(B + "Building")
                if el is None:
                    com.clear(); continue
                def attrs(e):
                    d = {}
                    for a in e:
                        if a.tag in (GEN + "stringAttribute", GEN + "intAttribute", GEN + "doubleAttribute"):
                            v = a.find(GEN + "value"); d[a.get("name")] = v.text if v is not None else None
                    return d
                d = attrs(el)
                parts = el.findall(B + "consistsOfBuildingPart/" + B + "BuildingPart")
                pa = [attrs(p) for p in parts]
                rt = el.find(B + "roofType")
                ptypes = [p.find(B + "roofType").text for p in parts if p.find(B + "roofType") is not None]
                hs = [float(x.get("GebaeudeTeilHoehe") or x.get("GebaeudeHoehe") or "nan") for x in pa]
                pitches = [float(x.get("Dachneigung") or "nan") for x in pa]
                rows.append({"oid": d.get("ALKISOID") or el.get(G + "id"), "district": z.rsplit("/", 1)[-1][:-9],
                             "creationDate": (el.find(CORE + "creationDate").text if el.find(CORE + "creationDate") is not None else None),
                             "roofType": rt.text if rt is not None else (max(set(ptypes), key=ptypes.count) if ptypes else None),
                             "n_parts": len(parts),
                             "height": float(d["GebaeudeHoehe"]) if d.get("GebaeudeHoehe") else (max(hs) if hs else None),
                             "pitch": float(d["Dachneigung"]) if d.get("Dachneigung") else (max(pitches) if pitches else None),
                             "ridge": float(d["Firsthoehe"]) if d.get("Firsthoehe") else None,
                             "eaves": float(d["MittlereTraufHoehe"]) if d.get("MittlereTraufHoehe") else None,
                             "abs_h": float(d["AbsoluteHoehe"]) if d.get("AbsoluteHoehe") else None,
                             "roof_area": float(d["Dachflaeche"]) if d.get("Dachflaeche") else None,
                             "roof_quality": d.get("QualitaetDacherkennung"), "function": (el.find(B + "function").text if el.find(B + "function") is not None else None),
                             "src_roof_h": d.get("DatenquelleDachhoehe"), "grundriss_akt": d.get("Grundrissaktualitaet")})
                com.clear()
                while com.getprevious() is not None:
                    del com.getparent()[0]
    print(z, len(rows), flush=True)
pd.DataFrame(rows).to_parquet(sys.argv[2])
