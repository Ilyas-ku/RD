"""Second stage: improve the Frankfurt building-age dataset.

Adds to the output of build_dataset.py:
  step 1  WSF-Evolution (first settlement year, 30 m) and GHSL built-up surface epochs 1975-2020 (100 m)
  step 2  Frankfurt Bebauungsplan validity date (planas.frankfurt.de WFS, bplan_rv)
  step 5  main vs auxiliary building (OSM address points + footprint size)
  step 4  morphology model trained on pseudo-labels from homogeneous Zensus cells, combined with
          the cell distribution and a count-preserving assignment inside every 100 m cell

Usage: python improve_dataset.py <input_dir> <stage1_parquet> <output_dir>
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from shapely.geometry import shape
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

IN = Path(sys.argv[1])
STAGE1 = Path(sys.argv[2])
OUT = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)

ZCLASSES = ["Vor1919", "a1919bis1949", "a1950bis1959", "a1960bis1969", "a1970bis1979",
            "a1980bis1989", "a1990bis1999", "a2000bis2009", "a2010bis2015", "a2016undspaeter"]
ZLABEL = {"Vor1919": "<1919", "a1919bis1949": "1919-1949", "a1950bis1959": "1950-1959",
          "a1960bis1969": "1960-1969", "a1970bis1979": "1970-1979", "a1980bis1989": "1980-1989",
          "a1990bis1999": "1990-1999", "a2000bis2009": "2000-2009", "a2010bis2015": "2010-2015",
          "a2016undspaeter": ">=2016"}
LABEL2Z = {v: k for k, v in ZLABEL.items()}
CLASS_START = dict(zip(ZCLASSES, [0, 1919, 1950, 1960, 1970, 1980, 1990, 2000, 2010, 2016]))
CLASS_END = dict(zip(ZCLASSES, [1918, 1949, 1959, 1969, 1979, 1989, 1999, 2009, 2015, 2100]))
K = len(ZCLASSES)

print("load stage 1")
b = gpd.read_parquet(STAGE1)
b = b.drop(columns=[c for c in b.columns if c.startswith("p_")] +
           ["zensus_class_est", "zensus_class_p", "nearby_housing_modal_class"], errors="ignore")
b = b.reset_index(drop=True)
res = (b["type"] == "residential").values
rep = b.geometry.representative_point()
cen = b.geometry.centroid

# ------------------------------------------------------------------ step 5: addresses / main buildings
print("step 5: addresses")
rows = []
with open(IN / "osm/addr.geojsonseq") as fh:
    for line in fh:
        line = line.strip().lstrip("\x1e")
        if not line:
            continue
        f = json.loads(line)
        t = f["geometry"]["type"]
        if t == "LineString":
            continue
        g = shape(f["geometry"])
        g = g if t == "Point" else g.representative_point()
        p = f["properties"]
        rows.append((p.get("addr:street"), p.get("addr:housenumber"), g))
addr = gpd.GeoDataFrame(rows, columns=["street", "hn", "geometry"], crs="EPSG:4326").to_crs(b.crs)
addr = addr.drop_duplicates(subset=["street", "hn"])
j = gpd.sjoin(addr, b[["geometry"]], predicate="within")
b["n_addr"] = j.groupby("index_right").size().reindex(b.index).fillna(0).astype(int)
first_addr = j.drop_duplicates("index_right").set_index("index_right")
b["addr"] = b["addr"].fillna((first_addr.street + " " + first_addr.hn).reindex(b.index))
MAIN_MIN_M2 = 60
b["is_main"] = (b.n_addr > 0) | (b.footprint_m2 >= MAIN_MIN_M2)
main_res = res & b.is_main.values
print("  main residential:", int(main_res.sum()), " auxiliary residential:", int((res & ~b.is_main.values).sum()))

# ------------------------------------------------------------------ step 1: WSF evolution + GHSL
print("step 1: WSF / GHSL")
ll = rep.to_crs("EPSG:4326")
with rasterio.open(IN / "wsf/wsf_evo_8_50.tif") as r:
    v = np.array([x[0] for x in r.sample(zip(ll.x, ll.y))])
    b["wsf_first_year"] = np.where(v > 0, v, np.nan)
    # neighbourhood: share of settled pixels in 5x5 window (~150 m) already settled in 1985
    win = r.read(1)
    rows_, cols_ = rasterio.transform.rowcol(r.transform, ll.x.values, ll.y.values)
rows_, cols_ = np.asarray(rows_), np.asarray(cols_)
sett = (win > 0).astype(float)
old = (win == 1985).astype(float)
from scipy.ndimage import uniform_filter
s5 = uniform_filter(sett, 5)
o5 = uniform_filter(old, 5)
b["wsf_share_settled_1985_150m"] = np.where(s5[rows_, cols_] > 0, o5[rows_, cols_] / np.maximum(s5[rows_, cols_], 1e-9), np.nan)

ghsl_epochs = [1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020]
gs = {}
tr = None
for e in ghsl_epochs:
    with rasterio.open(IN / f"ghsl/GHS_BUILT_S_E{e}_GLOBE_R2023A_54009_100_V1_0_R4_C19.tif") as r:
        if tr is None:
            tr = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True)
            mx, my = tr.transform(ll.x.values, ll.y.values)
        gs[e] = np.array([x[0] for x in r.sample(zip(mx, my))], dtype=float)
s2020 = np.where(gs[2020] > 0, gs[2020], np.nan)
for e in [1975, 1990, 2000, 2010]:
    b[f"ghsl_share_{e}"] = np.round(gs[e] / s2020, 3)
b["ghsl_built_m2_2020"] = gs[2020]

# ------------------------------------------------------------------ step 2: Bebauungsplaene
print("step 2: B-Plaene")
bp = json.load(open(IN / "bplan/bplan_rv.json"))
bpg = gpd.GeoDataFrame([{"bplan_nr": f["properties"]["projekt_nr"], "bplan_title": f["properties"]["titel"],
                         "bplan_date": f["properties"]["inkrafttreten"], "geometry": shape(f["geometry"])}
                        for f in bp["features"] if f["geometry"]], crs="EPSG:4326").to_crs(b.crs)  # GeoJSON output is lon/lat
bpg["bplan_year"] = pd.to_datetime(bpg.bplan_date, errors="coerce").dt.year
j = gpd.sjoin(gpd.GeoDataFrame(geometry=rep, crs=b.crs), bpg, predicate="within")
j = j.sort_values("bplan_year", ascending=False)
j = j[~j.index.duplicated(keep="first")]
b = b.join(j[["bplan_nr", "bplan_title", "bplan_year"]])
print("  buildings inside a valid B-Plan:", int(b.bplan_year.notna().sum()))

# ------------------------------------------------------------------ morphology features
print("features")
g = b.geometry.values
mrr = shapely.minimum_rotated_rectangle(g)
area = shapely.area(g)
per = shapely.length(g)
b["f_area"] = area
b["f_perimeter"] = per
b["f_compact"] = 4 * np.pi * area / np.maximum(per ** 2, 1e-9)
b["f_rect"] = area / np.maximum(shapely.area(mrr), 1e-9)
b["f_nvert"] = shapely.get_num_coordinates(g)
mc = shapely.get_coordinates(shapely.boundary(mrr), include_z=False)
# side lengths of the min rotated rectangle -> elongation
mr = np.array([np.array(shapely.get_coordinates(x)) for x in mrr], dtype=object)
def elong(c):
    if len(c) < 4:
        return np.nan
    d1 = np.hypot(*(c[1] - c[0])); d2 = np.hypot(*(c[2] - c[1]))
    return max(d1, d2) / max(min(d1, d2), 1e-6)
b["f_elong"] = [elong(c) for c in mr]
xy = np.c_[cen.x.values, cen.y.values]
tree = cKDTree(xy)
dist, idx = tree.query(xy, k=2)
b["f_nn_dist"] = dist[:, 1]
for rad in (50, 150):
    nb = tree.query_ball_point(xy, rad)
    b[f"f_n_{rad}m"] = [len(x) - 1 for x in nb]
    b[f"f_meanarea_{rad}m"] = [area[x].mean() for x in nb]
romer = Transformer.from_crs("EPSG:4326", b.crs, always_xy=True).transform(8.6821, 50.1106)
b["f_dist_center"] = np.hypot(xy[:, 0] - romer[0], xy[:, 1] - romer[1])
b["f_height"] = b.height
b["f_floors"] = b.floors
b["f_n_addr"] = b.n_addr
FEATS = ["f_area", "f_perimeter", "f_compact", "f_rect", "f_nvert", "f_elong", "f_nn_dist", "f_n_50m",
         "f_meanarea_50m", "f_n_150m", "f_meanarea_150m", "f_dist_center", "f_height", "f_floors", "f_n_addr",
         "wsf_first_year", "wsf_share_settled_1985_150m", "ghsl_share_1975", "ghsl_share_1990",
         "ghsl_share_2000", "ghsl_share_2010", "ghsl_built_m2_2020", "bplan_year"]

# ------------------------------------------------------------------ Zensus
print("zensus")
def load_z(path):
    z = pd.read_csv(path, sep=";", dtype=str)
    for c in ["Insgesamt_Gebaeude"] + ZCLASSES:
        z[c] = pd.to_numeric(z[c].str.replace("–", "0"), errors="coerce").fillna(0)
    return z.rename(columns={z.columns[0]: "cell"}).set_index("cell")
zdir = IN / "zensus/Gebaeude_nach_Baujahr"
b["cell1k"] = "CRS3035RES1000mN" + (np.floor(cen.y / 1000) * 1000).astype(int).astype(str) + "E" + (np.floor(cen.x / 1000) * 1000).astype(int).astype(str)
z100 = load_z(zdir / "Zensus2022_Baujahr_JZ_100m-Gitter.csv")
z100 = z100[z100.index.isin(b.cell100)]
z1k = load_z(zdir / "Zensus2022_Baujahr_JZ_1km-Gitter.csv")
z1k = z1k[z1k.index.isin(b.cell1k)]
city = z100[ZCLASSES].sum()
city_p = (city / city.sum()).values

b["known_cls"] = b.age_class.where(b.age_class_basis.str.startswith("known_year"), None).map(LABEL2Z)
b.loc[b.year_confidence == "low", "known_cls"] = None  # low-confidence parsed years are not used as truth

# main residential count per cell vs Zensus
mc_cnt = b[main_res].groupby("cell100").size()
cmp_ = pd.DataFrame({"zensus": z100.Insgesamt_Gebaeude, "main_res": mc_cnt}).fillna(0)
cell_stats = {"cells": int(len(cmp_)), "zensus_total": int(cmp_.zensus.sum()), "main_res_total": int(cmp_.main_res.sum()),
              "median_ratio_main_to_zensus": float((cmp_.main_res / cmp_.zensus.replace(0, np.nan)).median())}
print(" ", cell_stats)

# ------------------------------------------------------------------ step 4: model with pseudo-labels
print("step 4: model")
zp = z100[ZCLASSES].div(z100[ZCLASSES].sum(axis=1).replace(0, np.nan), axis=0)
homog = zp[(zp.max(axis=1) >= 0.9) & (z100.Insgesamt_Gebaeude >= 3)].idxmax(axis=1)
b["pseudo_cls"] = b.cell100.map(homog).where(main_res, None)
label = b.known_cls.where(main_res & b.known_cls.notna(), b.pseudo_cls)
train = label.notna().values
y = label[train].map({c: i for i, c in enumerate(ZCLASSES)}).values.astype(int)
FEATS = [f for f in FEATS if b.loc[main_res, f].nunique() > 1]  # drop constant / empty features
X = b[FEATS].astype(float).values
groups = b.cell1k.values[train]
print("  training buildings:", int(train.sum()), " class counts:", np.bincount(y, minlength=K).tolist())

def make_model():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=48,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)

oof = np.zeros((int(train.sum()), K))
for tr_i, te_i in GroupKFold(n_splits=5).split(X[train], y, groups):
    m = make_model().fit(X[train][tr_i], y[tr_i])
    pr = np.zeros((len(te_i), K)); pr[:, m.classes_] = m.predict_proba(X[train][te_i]); oof[te_i] = pr
model = make_model().fit(X[train], y)
P = np.zeros((len(b), K)); P[:, model.classes_] = model.predict_proba(X)
P[train] = oof  # never score a training building with a model that saw it
model_eval = {"oof_accuracy": float((oof.argmax(1) == y).mean()),
              "oof_accuracy_within_1_class": float((np.abs(oof.argmax(1) - y) <= 1).mean()),
              "oof_recall_by_class": {ZLABEL[ZCLASSES[k]]: float((oof.argmax(1)[y == k] == k).mean()) if (y == k).any() else None for k in range(K)},
              "n_train": int(train.sum())}
print(" ", model_eval)
# class-balanced model -> likelihood ratio (training prior is uniform after balancing)
LR = P / np.maximum(P.mean(axis=0, keepdims=True), 1e-9)
np.savez_compressed(OUT / "diag_model.npz", P=P, train=train, y=y)

ALPHA = 1.0  # smoothing: Zensus blanks 1-2 counts (CKM), so no class is impossible
def smooth(cnt):
    cnt = np.clip(np.asarray(cnt, float), 0, None)
    return (cnt + ALPHA * city_p) / (cnt.sum(axis=-1, keepdims=True) + ALPHA)

def post_from(prior, lr, tau):
    po = prior * lr ** tau
    return po / po.sum(axis=1, keepdims=True)

TAUS = [0.0, 0.25, 0.5, 0.75, 1.0]

# --- proxy evaluation, all classes: pseudo-labelled buildings, their own 100 m cell hidden,
#     prior = 1 km cell minus that 100 m cell; model probabilities are out-of-fold by 1 km block
pz = b.pseudo_cls.notna().values & main_res & b.known_cls.isna().values
c1 = z1k[ZCLASSES].reindex(b.cell1k[pz]).fillna(0).values
c100 = z100[ZCLASSES].reindex(b.cell100[pz]).fillna(0).values
rest = np.clip(c1 - c100, 0, None)
okp = rest.sum(1) >= 5
pri_p = smooth(rest[okp])
truth_p = b.pseudo_cls[pz].map({c: i for i, c in enumerate(ZCLASSES)}).values.astype(int)[okp]
lr_p = LR[pz][okp]
proxy_eval = {"n": int(okp.sum()), "prior_1km_mode": float((pri_p.argmax(1) == truth_p).mean()),
              "model_only": float((P[pz][okp].argmax(1) == truth_p).mean())}
for tau in TAUS[1:]:
    pr = post_from(pri_p, lr_p, tau).argmax(1)
    proxy_eval[f"posterior_tau_{tau}"] = float((pr == truth_p).mean())
    proxy_eval[f"posterior_tau_{tau}_within_1"] = float((np.abs(pr - truth_p) <= 1).mean())
proxy_eval["truth_class_distribution"] = np.bincount(truth_p, minlength=K).tolist()
print("  proxy eval (1 km prior, own cell hidden):", proxy_eval)
TAU = max(TAUS[1:], key=lambda t: (proxy_eval[f"posterior_tau_{t}"], -t))
if proxy_eval[f"posterior_tau_{TAU}"] <= proxy_eval["prior_1km_mode"]:
    TAU = 0.0
print("  chosen tau:", TAU)

# --- cell priors for main residential buildings
def cell_prior(subtract_known):
    known = b.known_cls.notna().values & main_res
    sub = (b[known].groupby(["cell100", "known_cls"]).size().unstack(fill_value=0)
           .reindex(columns=ZCLASSES, fill_value=0)) if subtract_known else None
    pri = np.full((len(b), K), np.nan)
    for cell, ix in b.index[main_res].groupby(b.cell100[main_res]).items():
        ix = np.asarray(ix)
        if cell in z100.index and z100.loc[cell, ZCLASSES].sum() > 0:
            cnt = z100.loc[cell, ZCLASSES].values.astype(float)
            if sub is not None and cell in sub.index:
                cnt = cnt - sub.loc[cell].values
            if np.clip(cnt, 0, None).sum() == 0:  # everything in the cell already known
                cnt = z100.loc[cell, ZCLASSES].values.astype(float)
        else:
            cc = b.cell1k[ix[0]]
            cnt = z1k.loc[cc, ZCLASSES].values.astype(float) if cc in z1k.index else city.values.astype(float)
            cnt = cnt / max(cnt.sum(), 1) * len(ix)
        pri[ix] = smooth(cnt)
    return pri

# --- evaluation on buildings with a known year (known buildings not subtracted, i.e. treated as unknown)
pri_e = cell_prior(subtract_known=False)
ev = b.known_cls.notna().values & main_res
truth = b.known_cls[ev].map({c: i for i, c in enumerate(ZCLASSES)}).values.astype(int)
eval_known = {"n": int(ev.sum()), "cell_mode_baseline": float((pri_e[ev].argmax(1) == truth).mean()),
              "model_only": float((P[ev].argmax(1) == truth).mean()),
              "truth_class_distribution": np.bincount(truth, minlength=K).tolist()}
p50 = truth >= 2
eval_known["post1950_n"] = int(p50.sum())
eval_known["post1950_cell_mode_baseline"] = float((pri_e[ev].argmax(1)[p50] == truth[p50]).mean())
for tau in TAUS[1:]:
    pr = post_from(pri_e[ev], LR[ev], tau).argmax(1)
    eval_known[f"posterior_tau_{tau}"] = float((pr == truth).mean())
    eval_known[f"post1950_posterior_tau_{tau}"] = float((pr[p50] == truth[p50]).mean())
print("  eval on known years:", eval_known)

# --- production
pri = cell_prior(subtract_known=True)
post = np.full((len(b), K), np.nan)
post[main_res] = post_from(pri[main_res], LR[main_res], TAU)

# ------------------------------------------------------------------ WSF as lower bound: when is it reliable?
lab_hi = label.map(CLASS_END)
w = b.wsf_first_year
sh = b.wsf_share_settled_1985_150m
wsf_eval = {}
for wmin in (1986, 1995, 2000):
    for shmax in (1.01, 0.3, 0.1):
        chk = label.notna() & (w >= wmin) & (sh.fillna(0) < shmax)
        if chk.sum():
            wsf_eval[f"wsf>={wmin}&share1985<{shmax}"] = {"n": int(chk.sum()),
                                                         "wrong": float((lab_hi[chk] < (w[chk] - 3)).mean())}
print("  WSF bound check:", wsf_eval)
good = {k: v for k, v in wsf_eval.items() if v["n"] >= 200 and v["wrong"] <= 0.10}
if good:
    rule = max(good, key=lambda k: good[k]["n"])
    wmin = int(rule.split("wsf>=")[1].split("&")[0]); shmax = float(rule.split("<")[1])
    ok = (w >= wmin) & (sh.fillna(0) < shmax)
    b["wsf_not_before"] = np.where(ok, w - 3, np.nan)
    wsf_eval["published_rule"] = rule
else:
    b["wsf_not_before"] = np.nan
    wsf_eval["published_rule"] = None

# ------------------------------------------------------------------ assemble outputs
print("assemble")
b["model_class"] = np.where(main_res, [ZLABEL[ZCLASSES[k]] for k in P.argmax(1)], None)  # model trained on main residential only
for k, c in enumerate(ZCLASSES):
    b["post_" + ZLABEL[c]] = np.round(post[:, k], 3)
has_pri = ~np.isnan(pri).any(axis=1)
pm = np.nan_to_num(pri).argmax(1)
b["cell_mode_class"] = [ZLABEL[ZCLASSES[k]] if h else None for k, h in zip(pm, has_pri)]
b["cell_mode_p"] = np.round(np.where(has_pri, np.nan_to_num(pri).max(1), np.nan), 3)

known_mask = b.age_class_basis.str.startswith("known_year").values
has_post = ~np.isnan(post).any(axis=1)
cls = np.where(has_post, np.nan_to_num(post).argmax(1), -1)
new_cls = pd.Series([ZLABEL[ZCLASSES[k]] if k >= 0 else None for k in cls], index=b.index)
b.loc[~known_mask, "age_class"] = new_cls[~known_mask]
b.loc[~known_mask, "age_class_basis"] = np.where(new_cls[~known_mask].notna(), "estimated:zensus_cell+model", "none")
pa = np.array([post[i, k] if k >= 0 else np.nan for i, k in enumerate(cls)])
b["age_class_p"] = np.round(np.where(known_mask, np.nan, pa), 3)

# auxiliary residential buildings: class of nearest main building (within 40 m), flagged
aux = res & ~b.is_main.values & ~known_mask
mains = np.where(b.age_class.notna().values & b.is_main.values & res)[0]
mt = cKDTree(xy[mains])
d, i = mt.query(xy[aux], k=1)
inh = np.where(d <= 40, b.age_class.values[mains[i]], None)
b.loc[aux, "age_class"] = inh
b.loc[aux, "age_class_basis"] = np.where(pd.notna(inh), "inherited:nearest_main_building", "none")

# non-residential without known year: only bounds/context, no class
nonres = ~res & ~known_mask
b.loc[nonres, "age_class"] = None
b.loc[nonres, "age_class_basis"] = "none"

keep = ["id", "lon", "lat", "addr", "n_addr", "type", "subtype", "subtype_raw", "is_main", "footprint_m2",
        "height", "floors", "year", "decade", "year_source", "year_confidence", "age_class", "age_class_basis",
        "age_class_p"] + ["post_" + ZLABEL[c] for c in ZCLASSES] + [
        "model_class", "cell_mode_class", "cell_mode_p", "wsf_first_year", "wsf_not_before",
        "wsf_share_settled_1985_150m", "ghsl_share_1975", "ghsl_share_1990", "ghsl_share_2000", "ghsl_share_2010",
        "bplan_nr", "bplan_title", "bplan_year", "osm_id", "osm_date_raw", "wd_item", "wd_label", "wd_year",
        "is_denkmal", "dk_id", "dk_name", "dk_url", "dk_year", "dk_parse", "osm_year",
        "wp_nr", "wp_name", "wp_bauzeit", "wp_year", "cell100",
        "geometry_source", "geometry"]
outg = b[keep]
outg.to_parquet(OUT / "frankfurt_buildings_age.parquet", compression="zstd")
outg.drop(columns="geometry").to_csv(OUT / "frankfurt_buildings_age.csv.gz", index=False, compression="gzip")

N = len(b)
basis = b.age_class_basis.where(~b.age_class_basis.str.startswith("known_year"), "known_year")
ap = b.age_class_p
stats = {
    "buildings_total": N,
    "residential_main": int(main_res.sum()), "residential_aux": int((res & ~b.is_main.values).sum()),
    "non_residential": int((~res).sum()),
    "basis_counts": basis.value_counts().to_dict(),
    "known_year_by_confidence": b.year_confidence.value_counts().to_dict(),
    "assigned_p_ge_0_8": int((ap >= 0.8).sum()), "assigned_p_ge_0_5": int((ap >= 0.5).sum()),
    "non_residential_without_year": int(nonres.sum()),
    "non_residential_with_wsf_bound": int((nonres & b.wsf_not_before.notna().values).sum()),
    "all_with_wsf_bound": int(b.wsf_not_before.notna().sum()),
    "cells_main_vs_zensus": cell_stats,
    "model_eval_spatial_cv_pseudo_labels": model_eval,
    "features_used": FEATS,
    "eval_on_known_years": eval_known,
    "proxy_eval_1km_prior": proxy_eval,
    "chosen_tau": TAU,
    "wsf_bound_check": wsf_eval,
    "age_class_counts_main_residential": b.loc[main_res, "age_class"].value_counts().to_dict(),
    "zensus_city_distribution": {ZLABEL[c]: int(v) for c, v in city.items()},
}
json.dump(stats, open(OUT / "coverage_stats.json", "w"), indent=2, ensure_ascii=False, default=str)
print(json.dumps(stats, indent=2, ensure_ascii=False, default=str))
