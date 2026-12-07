"""Build a per-building construction-year dataset for Frankfurt am Main.

Base footprints: EUBUCCO v0.2 (city_id DE06412000; footprints mostly from Hessen ALKIS).
Year sources (in priority order):
  1. OpenStreetMap tags start_date / building:start_date / year_of_construction / construction_date
  2. Wikidata (P571 inception / P1619 opening) for items whose class is a building
  3. Hessen monument register (denkx WFS, Baudenkmal) - year parsed from description text
  4. Zensus 2022, 100 m grid, buildings with living space by decade (residential only, probabilistic)
     fallback: 1 km grid

Usage: python build_dataset.py <input_dir> <output_dir>
"""
import html
import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import shape

IN = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
CRS = "EPSG:3035"
YMIN, YMAX = 1000, 2026

ZCLASSES = ["Vor1919", "a1919bis1949", "a1950bis1959", "a1960bis1969", "a1970bis1979",
            "a1980bis1989", "a1990bis1999", "a2000bis2009", "a2010bis2015", "a2016undspaeter"]
ZLABEL = {"Vor1919": "<1919", "a1919bis1949": "1919-1949", "a1950bis1959": "1950-1959",
          "a1960bis1969": "1960-1969", "a1970bis1979": "1970-1979", "a1980bis1989": "1980-1989",
          "a1990bis1999": "1990-1999", "a2000bis2009": "2000-2009", "a2010bis2015": "2010-2015",
          "a2016undspaeter": ">=2016"}


def zclass(year):
    if pd.isna(year):
        return None
    y = int(year)
    if y < 1919: return "Vor1919"
    if y <= 1949: return "a1919bis1949"
    if y <= 1959: return "a1950bis1959"
    if y <= 1969: return "a1960bis1969"
    if y <= 1979: return "a1970bis1979"
    if y <= 1989: return "a1980bis1989"
    if y <= 1999: return "a1990bis1999"
    if y <= 2009: return "a2000bis2009"
    if y <= 2015: return "a2010bis2015"
    return "a2016undspaeter"


YEAR_RE = re.compile(r"(?<!\d)(1[0-9]{3}|20[0-2][0-9])(?!\d)")


def parse_osm_date(v):
    """Return (year, approx_flag). Only values with an explicit 4-digit year are used."""
    if not v:
        return None, None
    v = str(v)
    ys = [int(y) for y in YEAR_RE.findall(v) if YMIN <= int(y) <= YMAX]
    if not ys:
        return None, None  # e.g. 'C19', '16. Jahrhundert' -> not usable at decade level
    approx = bool(re.search(r"~|\.\.|s\b|/|-\d{4}|\?|before|after|early|late|ca", v)) and not re.fullmatch(r"\d{4}(-\d{2}){0,2}", v)
    return ys[0], approx


# Denkmal text: prefer explicit construction phrases, else first year in text
DK_PATTERNS = [
    re.compile(r"Baujahr\w*\s*:?\s*(?:um|ca\.?|etwa|nach|vor)?\s*(1[0-9]{3}|20[0-2][0-9])"),
    re.compile(r"\b(?:erbaut|errichtet|entstanden|gebaut|erstellt|fertiggestellt|datiert|bez\.|bezeichnet)\s+(?:um|ca\.|etwa|im Jahr|in den Jahren|zwischen|ab|bis)?\s*(1[0-9]{3}|20[0-2][0-9])"),
    re.compile(r"\b(?:von|um|aus|ab)\s+(?:ca\.\s+|etwa\s+)?(1[0-9]{3}|20[0-2][0-9])"),
]


def parse_denkmal(txt):
    if not txt:
        return None, None
    t = html.unescape(re.sub(r"<[^>]+>", " ", txt))
    for i, p in enumerate(DK_PATTERNS):
        m = p.search(t)
        if m and YMIN <= int(m.group(1)) <= YMAX:
            return int(m.group(1)), ("phrase" if i < 2 else "von/um")
    ys = [int(y) for y in YEAR_RE.findall(t) if YMIN <= int(y) <= YMAX]
    if ys:
        return ys[0], "first_year"
    return None, None


# ---------------------------------------------------------------- base footprints
print("load EUBUCCO")
b = gpd.read_parquet(IN / "eubucco/fra_eubucco.parquet").to_crs(CRS)
b = b[["id", "type", "subtype", "subtype_raw", "height", "floors", "geometry_source",
       "construction_year", "construction_year_source", "geometry"]].copy()
for c in ["type", "subtype", "geometry_source", "construction_year_source"]:
    b[c] = b[c].astype(str).replace({"nan": None, "None": None})
b["height"] = b["height"].astype(float)
b["floors"] = b["floors"].astype(float)
b["footprint_m2"] = b.geometry.area.round(1)
b = b.reset_index(drop=True)
pts = b.copy()
pts["geometry"] = b.geometry.representative_point()

# ---------------------------------------------------------------- OSM
print("load OSM")
rows = []
with open(IN / "osm/ffm_buildings.geojsonseq") as fh:
    for line in fh:
        line = line.strip().lstrip("\x1e")
        if not line:
            continue
        f = json.loads(line)
        if f["geometry"]["type"] not in ("Polygon", "MultiPolygon"):
            continue
        p = f["properties"]
        if "building" not in p:
            continue
        raw = None
        for k in ("start_date", "building:start_date", "year_of_construction", "construction_date"):
            if p.get(k):
                raw = p[k]
                break
        street, hn = p.get("addr:street"), p.get("addr:housenumber")
        if raw is None and not (street and hn):
            continue
        y, approx = parse_osm_date(raw)
        rows.append({"osm_id": f"{p.get('@type', '')[:1]}{p.get('@id', '')}", "osm_date_raw": raw,
                     "osm_year": y, "osm_approx": approx,
                     "addr": f"{street} {hn}" if street and hn else None,
                     "geometry": shape(f["geometry"])})
osm = gpd.GeoDataFrame(rows, crs="EPSG:4326").to_crs(CRS)
print("  OSM polygons with date or address:", len(osm), " with usable year:", osm.osm_year.notna().sum())
j = gpd.sjoin(pts[["geometry"]], osm, predicate="within", how="inner")
j = j[~j.index.duplicated(keep="first")]
b = b.join(j[["osm_id", "osm_date_raw", "osm_year", "osm_approx", "addr"]])

# ---------------------------------------------------------------- Wikidata
print("load Wikidata")
wd = pd.read_csv(IN / "wd/wd.csv")
wd["classLabel"] = wd["classLabel"].fillna("").str.lower()
BUILD_KW = ["gebäude", "haus", "wolkenkratzer", "kirche", "villa", "palast", "palais", "turm", "bahnhof",
            "halle", "schloss", "burg", "kapelle", "synagoge", "moschee", "mühle", "bauwerk", "bürgerhaus",
            "building", "tower", "skyscraper", "church", "mansion"]
BAD_KW = ["zerstört", "haltestelle", "straße", "brücke", "organisation", "skulptur", "gebiet", "platz",
          "unternehmen", "ensemble", "siedlung", "friedhof", "park"]
cls = wd.groupby("item")["classLabel"].apply(lambda s: " | ".join(sorted(set(s))))
good = cls[cls.apply(lambda s: any(k in s for k in BUILD_KW) and not any(k in s for k in BAD_KW))].index
wd = wd[wd.item.isin(good)].copy()
wd["date"] = wd["inception"].fillna(wd["openDate"])
wd["wd_year"] = wd["date"].astype(str).str.extract(r"^(-?\d{4})")[0].astype(float)
wd = wd[(wd.wd_year >= YMIN) & (wd.wd_year <= YMAX)]
wd = wd.sort_values("wd_year").drop_duplicates("item")
xy = wd["coord"].str.extract(r"Point\(([-\d.]+) ([-\d.]+)\)").astype(float)
wdg = gpd.GeoDataFrame({"wd_item": wd.item.str.rsplit("/", n=1).str[-1].values,
                        "wd_label": wd.itemLabel.values, "wd_year": wd.wd_year.values},
                       geometry=gpd.points_from_xy(xy[0], xy[1]), crs="EPSG:4326").to_crs(CRS)
j = gpd.sjoin(wdg, b[["geometry"]], predicate="within", how="inner")
j = j.sort_values("wd_year").drop_duplicates("index_right").set_index("index_right")
b = b.join(j[["wd_item", "wd_label", "wd_year"]])
print("  Wikidata building items:", len(wdg), " matched to footprints:", len(j))

# ---------------------------------------------------------------- Denkmal
print("load Denkmal")
dk = json.load(open(IN / "denk/fra_denkmal.json"))
rows = []
for f in dk["features"]:
    if not f["geometry"]:
        continue
    y, how = parse_denkmal(f["properties"].get("legalFoundationDocument"))
    rows.append({"dk_id": f["properties"]["inspireID"], "dk_name": f["properties"]["siteName"],
                 "dk_url": f["properties"]["publicationSource"], "dk_year": y, "dk_parse": how,
                 "geometry": shape(f["geometry"])})
dkg = gpd.GeoDataFrame(rows, crs="EPSG:25832").to_crs(CRS)
print("  Denkmal objects:", len(dkg), " with parsed year:", dkg.dk_year.notna().sum())
dpoly = dkg[dkg.geom_type.isin(["Polygon", "MultiPolygon"])]
dother = dkg[~dkg.geom_type.isin(["Polygon", "MultiPolygon"])]
j1 = gpd.sjoin(pts[["geometry"]], dpoly, predicate="within", how="inner")
j1 = j1[~j1.index.duplicated(keep="first")]
j2 = gpd.sjoin(b[["geometry"]], dother, predicate="intersects", how="inner")
j2 = j2[~j2.index.duplicated(keep="first")]
jd = pd.concat([j1, j2[~j2.index.isin(j1.index)]])
b = b.join(jd[["dk_id", "dk_name", "dk_url", "dk_year", "dk_parse"]])
b["is_denkmal"] = b.dk_id.notna()

# year extracted from the monument text by a language model (see llm/ prompt in README); replaces the regex
llm_path = IN / "llm/llm_years.json"
if llm_path.exists():
    llm = json.load(open(llm_path))
    def _ly(r):
        y = r.get("year_to") or r.get("year")  # completion year (Bezugsfertigstellung) for ranges
        return y if y and YMIN <= y <= YMAX else None
    b["dk_llm_year"] = b.dk_id.map(lambda i: _ly(llm[i]) if i in llm else None).astype(float)
    b["dk_llm_precision"] = b.dk_id.map(lambda i: llm[i]["precision"] if i in llm else None)
    b["dk_llm_pre1900"] = b.dk_id.map(lambda i: bool(llm[i].get("century_le_19")) if i in llm else None)
    # regex result only for monuments the language model did not read
    b["dk_year_regex"] = b["dk_year"]
    b.loc[b.dk_llm_precision.notna(), "dk_year"] = np.nan
else:
    b["dk_llm_year"] = np.nan; b["dk_llm_precision"] = None; b["dk_llm_pre1900"] = None
    b["dk_year_regex"] = b["dk_year"]

# Wikipedia articles with coordinates in Frankfurt (dewiki dump): infobox year fields / "Erbaut in den ..." categories
art_path = IN / "wp2/ffm_articles.jsonl"
b["wpa_title"] = None; b["wpa_year"] = np.nan; b["wpa_decade"] = np.nan
if art_path.exists():
    STRONG = {"baujahr", "fertigstellung", "fertiggestellt", "bauende", "erbaut", "errichtet", "errichtung",
              "bauzeit", "bauzeitraum", "baubeginn"}
    rows = []
    for line in open(art_path):
        a = json.loads(line)
        # not a single building: stations (often underground), streets, squares, estates, bridges, companies, events
        if re.search(r"U-Bahn|S-Bahn|Bahnhof|Haltestelle|Station|Straße|straße|Platz|platz|Siedlung|Brücke|brücke|"
                     r"Ausstellung|Park\b|Friedhof|Viertel| AG\b|GmbH", a["title"]) or \
           any(re.match(r"(Unternehmen|Ehemaliges Unternehmen|Straße|Platz|Brücke|Bahnhof|U-Bahnhof|Park|Friedhof|Siedlung|"
                                  r"Abgegangen|Zerstört|Abgerissen|Denkmal in|Skulptur|Brunnen|Bronzeskulptur)", c) for c in a["cats"]):
            continue
        is_struct = any(re.match(r"(Erbaut |Bauwerk|Hochhaus|Kirchengebäude|Wohngebäude|Bürogebäude|Kulturdenkmal|Villa|Fachwerkhaus|Turm)", c) for c in a["cats"])
        yr = None
        flds = {k.lower(): v for k, v in a["fields"]}
        for key in ("fertigstellung", "fertiggestellt", "bauende", "baujahr", "erbaut", "errichtet", "errichtung", "bauzeit", "bauzeitraum"):
            if key in flds:
                ys = [int(y) for y in YEAR_RE.findall(re.sub(r"<ref.*?(</ref>|/>)", "", flds[key])) if YMIN <= int(y) <= YMAX]
                if ys:
                    yr = max(ys) if key in ("bauzeit", "bauzeitraum") else ys[0]  # completion year
                    break
        if yr is None and is_struct:
            for key in ("einweihung", "eröffnung", "inbetriebnahme"):
                if key in flds:
                    ys = [int(y) for y in YEAR_RE.findall(flds[key]) if YMIN <= int(y) <= YMAX]
                    if ys:
                        yr = ys[0]; break
        dec = None
        for c in a["cats"]:
            m = re.match(r"Erbaut in den (\d{4})er Jahren", c)
            if m:
                dec = int(m.group(1)); break
        if yr is None and dec is None:
            continue
        if not is_struct and not (set(flds) & STRONG):
            continue
        rows.append({"wpa_title": a["title"], "wpa_year": yr, "wpa_decade": dec, "lat": a["lat"], "lon": a["lon"]})
    if rows:
        ar = pd.DataFrame(rows)
        ag = gpd.GeoDataFrame(ar, geometry=gpd.points_from_xy(ar.lon, ar.lat), crs="EPSG:4326").to_crs(CRS)
        ja = gpd.sjoin_nearest(ag, b[["geometry"]], max_distance=10, distance_col="wpa_dist")
        ja = ja.sort_values("wpa_dist").drop_duplicates("index_right").set_index("index_right")
        for c in ["wpa_title", "wpa_year", "wpa_decade"]:
            b[c] = ja[c].reindex(b.index)
        print("  Wikipedia articles with a date:", len(ar), " matched to footprints:", len(ja))

# ---------------------------------------------------------------- Wikipedia monument lists (dewiki dump)
print("load Wikipedia lists")
def parse_bauzeit(v):
    """Return (year, class_only). class_only='Vor1919' for centuries <= 19th without a year."""
    if not v:
        return None, None
    v = html.unescape(re.sub(r"<ref.*?(</ref>|/>)|\[\[[^\]|]*\||[\[\]']", "", v))
    ys = [int(y) for y in YEAR_RE.findall(v) if YMIN <= int(y) <= YMAX]
    if ys:
        return ys[0], None
    m = re.search(r"(\d{1,2})\.\s*(Jahrhundert|Jh)", v)
    if m and int(m.group(1)) <= 19:
        return None, "Vor1919"
    return None, None

wp_pages = json.load(open(IN / "wp/ffm_lists.json"))
rows = []
for title, txt in wp_pages.items():
    for row in re.findall(r"\{\{Denkmalliste Hessen Tabellenzeile(.*?)\n\}\}", html.unescape(txt), re.S):
        f = dict((k.strip(), v.strip()) for k, v in re.findall(r"\n\|\s*([^=\n]+?)\s*=([^\n]*)", row))
        y, co = parse_bauzeit(f.get("Bauzeit"))
        try:
            ns, ew = float(f.get("NS", "")), float(f.get("EW", ""))
        except ValueError:
            ns = ew = np.nan
        rows.append({"wp_nr": f.get("Nummer"), "wp_name": f.get("Bezeichnung"), "wp_bauzeit": f.get("Bauzeit"),
                     "wp_year": y, "wp_class_only": co, "wp_list": title, "lat": ns, "lon": ew})
wp = pd.DataFrame(rows).drop_duplicates("wp_nr")
wp = wp[wp.wp_year.notna() | wp.wp_class_only.notna()]
print("  list rows with usable Bauzeit:", len(wp))
b["dk_nr"] = b.dk_url.str.extract(r"/(\d+)/?$")[0]
by_nr = b[["dk_nr"]].reset_index().merge(wp, left_on="dk_nr", right_on="wp_nr").set_index("index")
rest = wp[~wp.wp_nr.isin(by_nr.wp_nr) & wp.lat.notna()]
wpg = gpd.GeoDataFrame(rest, geometry=gpd.points_from_xy(rest.lon, rest.lat), crs="EPSG:4326").to_crs(CRS)
by_pt = gpd.sjoin(wpg, b[["geometry"]], predicate="within").drop_duplicates("index_right").set_index("index_right")
wcols = ["wp_nr", "wp_name", "wp_bauzeit", "wp_year", "wp_class_only"]
wj = pd.concat([by_nr[wcols], by_pt[~by_pt.index.isin(by_nr.index)][wcols]])
wj = wj[~wj.index.duplicated(keep="first")]
b = b.join(wj)
print("  footprints matched to Wikipedia list rows:", int(b.wp_nr.notna().sum()))

# ---------------------------------------------------------------- combine known years
b["year"] = np.nan
b["year_source"] = None
for col, src in [("osm_year", "osm"), ("wp_year", "wikipedia_list"), ("wpa_year", "wikipedia_article"),
                 ("wd_year", "wikidata"), ("dk_llm_year", "denkmal_llm"), ("dk_year", "denkmal_text")]:
    m = b["year"].isna() & b[col].notna()
    b.loc[m, "year"] = b.loc[m, col]
    b.loc[m, "year_source"] = src
b["year_confidence"] = None
b.loc[b.year_source == "osm", "year_confidence"] = np.where(b.loc[b.year_source == "osm", "osm_approx"] == True, "medium", "high")
b.loc[b.year_source == "wikidata", "year_confidence"] = "high"
b.loc[b.year_source == "wikipedia_list", "year_confidence"] = "high"
b.loc[b.year_source == "wikipedia_article", "year_confidence"] = "high"
b.loc[b.year_source == "denkmal_llm", "year_confidence"] = np.where(
    b.loc[b.year_source == "denkmal_llm", "dk_llm_precision"].isin(["exact", "range"]), "high", "medium")
b.loc[b.year_source == "denkmal_text", "year_confidence"] = np.where(
    b.loc[b.year_source == "denkmal_text", "dk_parse"] == "first_year", "low", "medium")
b["decade"] = (b.year // 10 * 10).astype("Int64")
b["zensus_class_known"] = b.year.apply(zclass)
# Wikipedia rows that only give a century (<= 19th): class known (<1919), year unknown
co = b.year.isna() & b.wp_class_only.notna()
b.loc[co, "zensus_class_known"] = b.loc[co, "wp_class_only"]
b.loc[co, "year_source"] = "wikipedia_list"
b.loc[co, "year_confidence"] = "class_only"
# decade-only from "Erbaut in den 19x0er Jahren" when the decade lies inside one census class
def dec_class(d):
    if pd.isna(d): return None
    a, z = zclass(d), zclass(d + 9)
    return a if a == z else None
co = b.zensus_class_known.isna() & b.wpa_decade.notna()
b.loc[co, "zensus_class_known"] = b.loc[co, "wpa_decade"].apply(dec_class)
co = co & b.zensus_class_known.notna()
b.loc[co, "year_source"] = "wikipedia_article"; b.loc[co, "year_confidence"] = "class_only"
b.loc[co, "decade"] = b.loc[co, "wpa_decade"].astype(int)
# monument texts that only say "18. Jahrhundert" etc.
co = b.zensus_class_known.isna() & (b.dk_llm_precision == "century") & (b.dk_llm_pre1900 == True)
b.loc[co, "zensus_class_known"] = "Vor1919"
b.loc[co, "year_source"] = "denkmal_llm"; b.loc[co, "year_confidence"] = "class_only"

# ---------------------------------------------------------------- Zensus 2022
print("load Zensus")
def load_z(path, res):
    z = pd.read_csv(path, sep=";", dtype=str)
    for c in ["Insgesamt_Gebaeude"] + ZCLASSES:
        z[c] = pd.to_numeric(z[c].str.replace("–", "0").str.replace(",", "."), errors="coerce").fillna(0)
    z = z.rename(columns={z.columns[0]: "cell"})
    return z.set_index("cell")

zdir = IN / "zensus/Gebaeude_nach_Baujahr"
cx = b.geometry.centroid.x
cy = b.geometry.centroid.y
b["cell100"] = "CRS3035RES100mN" + (np.floor(cy / 100) * 100).astype(int).astype(str) + "E" + (np.floor(cx / 100) * 100).astype(int).astype(str)
b["cell1k"] = "CRS3035RES1000mN" + (np.floor(cy / 1000) * 1000).astype(int).astype(str) + "E" + (np.floor(cx / 1000) * 1000).astype(int).astype(str)
z100 = load_z(zdir / "Zensus2022_Baujahr_JZ_100m-Gitter.csv", 100)
z100 = z100[z100.index.isin(b.cell100)]
z1k = load_z(zdir / "Zensus2022_Baujahr_JZ_1km-Gitter.csv", 1000)
z1k = z1k[z1k.index.isin(b.cell1k)]
print("  Zensus 100m cells in Frankfurt:", len(z100), " buildings with living space:", int(z100.Insgesamt_Gebaeude.sum()))

res = b["type"] == "residential"

def safe_idxmax(p):
    ok = p.notna().any(axis=1)
    out = pd.Series(None, index=p.index, dtype=object)
    if ok.any():
        out[ok] = p[ok].fillna(-1).idxmax(axis=1)
    return out


# validation: how often does the modal Zensus class of the cell equal the known class?
def modal(dist):
    s = dist.sum(axis=1)
    p = dist.div(s.replace(0, np.nan), axis=0)
    return safe_idxmax(p), p.max(axis=1)

val = b[res & b.zensus_class_known.notna()].copy()
vd = z100.reindex(val.cell100)[ZCLASSES].fillna(0)
vd.index = val.index
val["z_mode"], val["z_p"] = modal(vd)
val = val[val.z_mode.notna()]
val["hit"] = val.z_mode == val.zensus_class_known
val_summary = {
    "n": int(len(val)),
    "hit_rate": float(val.hit.mean()) if len(val) else None,
    "hit_rate_by_p": {str(k): v for k, v in val.groupby(pd.cut(val.z_p, [0, .5, .8, 1.0001]), observed=True)["hit"].agg(["mean", "size"]).to_dict("index").items()},
    "hit_rate_by_source": val.groupby("year_source")["hit"].agg(["mean", "size"]).to_dict("index"),
    "hit_rate_by_known_class": val.groupby("zensus_class_known")["hit"].agg(["mean", "size"]).to_dict("index"),
}
print("  validation:", val_summary)

# subtract known residential buildings from cell counts, then impute the rest
known_cnt = (b[res & b.zensus_class_known.notna()].groupby(["cell100", "zensus_class_known"]).size()
             .unstack(fill_value=0).reindex(columns=ZCLASSES, fill_value=0))
zr = z100[ZCLASSES].copy()
zr = zr.sub(known_cnt.reindex(zr.index).fillna(0), fill_value=0).clip(lower=0)
need = res & b.zensus_class_known.isna()
d100 = zr.reindex(b.loc[need, "cell100"]).fillna(0)
d100.index = b.index[need]
d1k = z1k[ZCLASSES].reindex(b.loc[need, "cell1k"]).fillna(0)
d1k.index = b.index[need]
use1k = d100.sum(axis=1) == 0
dist = d100.where(~use1k, d1k, axis=0)
src = np.where(use1k, "zensus_1km", "zensus_100m")
src = np.where(dist.sum(axis=1) == 0, None, src)
p = dist.div(dist.sum(axis=1).replace(0, np.nan), axis=0)
b.loc[need, "zensus_class_est"] = safe_idxmax(p)
b.loc[need, "zensus_class_p"] = p.max(axis=1).round(3)
b.loc[need, "est_source"] = src
for c in ZCLASSES:
    b.loc[need, "p_" + c] = p[c].round(3)

# area proxy for non-residential (NOT an estimate of the building itself: age mix of nearby housing)
nr = (~res) & b.zensus_class_known.isna()
d = z100[ZCLASSES].reindex(b.loc[nr, "cell100"]).fillna(0)
d.index = b.index[nr]
d1 = z1k[ZCLASSES].reindex(b.loc[nr, "cell1k"]).fillna(0)
d1.index = b.index[nr]
d = d.where(d.sum(axis=1) > 0, d1, axis=0)
pp = d.div(d.sum(axis=1).replace(0, np.nan), axis=0)
b.loc[nr, "nearby_housing_modal_class"] = safe_idxmax(pp)

# ---------------------------------------------------------------- final columns
b["age_class"] = b.zensus_class_known.fillna(b.zensus_class_est).map(ZLABEL)
b["age_class_basis"] = np.select(
    [b.zensus_class_known.notna(), b.zensus_class_est.notna()],
    ["known_year:" + b.year_source.fillna(""), "estimated:" + b.est_source.fillna("")], default="none")
b["zensus_class_est"] = b.zensus_class_est.map(ZLABEL)
b["nearby_housing_modal_class"] = b.nearby_housing_modal_class.map(ZLABEL)
ll = b.geometry.centroid.to_crs("EPSG:4326")
b["lon"] = ll.x.round(6)
b["lat"] = ll.y.round(6)
b["year"] = b.year.astype("Int64")

cols = ["id", "lon", "lat", "addr", "type", "subtype", "subtype_raw", "footprint_m2", "height", "floors",
        "year", "decade", "year_source", "year_confidence", "age_class", "age_class_basis",
        "zensus_class_est", "zensus_class_p"] + ["p_" + c for c in ZCLASSES] + [
        "nearby_housing_modal_class", "osm_id", "osm_date_raw", "wd_item", "wd_label", "wd_year",
        "is_denkmal", "dk_id", "dk_name", "dk_url", "dk_year", "dk_parse", "osm_year",
        "wp_nr", "wp_name", "wp_bauzeit", "wp_year", "dk_llm_year", "dk_llm_precision",
        "wpa_title", "wpa_year", "wpa_decade",
        "cell100", "geometry_source"]
out = b[cols + ["geometry"]]
out.to_parquet(OUT / "stage1.parquet", compression="zstd")
out.drop(columns="geometry").to_csv(OUT / "frankfurt_buildings_age.csv.gz", index=False, compression="gzip")

# ---------------------------------------------------------------- coverage stats
N = len(b)
stats = {
    "buildings_total": N,
    "residential": int(res.sum()), "non_residential": int((~res).sum()),
    "known_year_total": int(b.year.notna().sum()),
    "known_by_source": b.year_source.value_counts().to_dict(),
    "known_by_confidence": b.year_confidence.value_counts().to_dict(),
    "known_residential": int((res & b.year.notna()).sum()),
    "known_non_residential": int((~res & b.year.notna()).sum()),
    "estimated_residential": int(b.zensus_class_est.notna().sum()),
    "estimated_by_source": b.est_source.value_counts().to_dict(),
    "estimated_p_ge_0_8": int((b.zensus_class_p >= 0.8).sum()),
    "estimated_p_ge_0_5": int((b.zensus_class_p >= 0.5).sum()),
    "estimated_p_eq_1": int((b.zensus_class_p >= 0.999).sum()),
    "no_info": int((b.age_class.isna()).sum()),
    "no_info_non_residential": int((~res & b.age_class.isna()).sum()),
    "zensus_buildings_with_living_space": int(z100.Insgesamt_Gebaeude.sum()),
    "osm_conflict_check": None,
    "validation_zensus_mode_vs_known": val_summary,
    "age_class_counts": b.age_class.value_counts().to_dict(),
}
both = b[b.osm_year.notna() & b.dk_year.notna()]
stats["osm_vs_denkmal"] = {"n": int(len(both)),
                           "same_decade": float(((both.osm_year // 10) == (both.dk_year // 10)).mean()) if len(both) else None,
                           "same_zensus_class": float((both.osm_year.apply(zclass) == both.dk_year.apply(zclass)).mean()) if len(both) else None}
def agree(a, c):
    both = b[b[a].notna() & b[c].notna()]
    return {"n": int(len(both)),
            "same_decade": float(((both[a] // 10) == (both[c] // 10)).mean()) if len(both) else None,
            "same_zensus_class": float((both[a].apply(zclass) == both[c].apply(zclass)).mean()) if len(both) else None}
stats["agreement"] = {f"{a}_vs_{c}": agree(a, c) for a, c in [
    ("osm_year", "dk_llm_year"), ("osm_year", "dk_year_regex"), ("wd_year", "dk_llm_year"), ("wd_year", "dk_year_regex"), ("wpa_year", "dk_llm_year"),
    ("osm_year", "wp_year"), ("osm_year", "wpa_year"), ("wp_year", "wpa_year"), ("wd_year", "wpa_year")]}
# regex vs language model on the same monuments (regex re-run, before it was blanked)
json.dump(stats, open(OUT / "coverage_stats.json", "w"), indent=2, default=str, ensure_ascii=False)
print(json.dumps(stats, indent=2, default=str, ensure_ascii=False))
