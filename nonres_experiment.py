"""Step 6 experiment (NOT adopted): decade model for non-residential buildings trained on their known years.
usage: python nonres_experiment.py <stage2 parquet>   (results: output/nonres_experiment.txt)"""
import sys, numpy as np, pandas as pd, geopandas as gpd, shapely
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
b = gpd.read_parquet(sys.argv[1])
CL = ["<1919","1919-1949","1950-1959","1960-1969","1970-1979","1980-1989","1990-1999","2000-2009","2010-2015",">=2016"]
K = len(CL)
g = b.geometry.values; area = shapely.area(g); per = shapely.length(g)
mrr = shapely.minimum_rotated_rectangle(g)
b["f_compact"] = 4*np.pi*area/np.maximum(per**2,1e-9); b["f_rect"] = area/np.maximum(shapely.area(mrr),1e-9)
b["f_nvert"] = shapely.get_num_coordinates(g); b["f_area"] = area
cen = b.geometry.centroid; xy = np.c_[cen.x, cen.y]; tree = cKDTree(xy)
for r in (50,150):
    nb = tree.query_ball_point(xy, r); b[f"f_n_{r}"] = [len(x)-1 for x in nb]; b[f"f_ma_{r}"] = [area[x].mean() for x in nb]
b["f_dist_c"] = np.hypot(xy[:,0]-xy[:,0].mean(), xy[:,1]-xy[:,1].mean())
# neighbourhood age of residential main buildings (estimated/known), 150 m
res = (b["type"]=="residential").values & b.age_class.notna().values & b.is_main.values
cidx = b.age_class.map({c:i for i,c in enumerate(CL)})
rt = cKDTree(xy[res]); rc = cidx.values[res].astype(float)
nb = rt.query_ball_point(xy, 150)
for k in range(K):
    b[f"f_res_share_{k}"] = [np.mean(rc[x]==k) if len(x) else np.nan for x in nb]
b["f_res_mean"] = [rc[x].mean() if len(x) else np.nan for x in nb]
for c in ["subtype","subtype_raw"]:
    b["f_"+c] = b[c].astype("category").cat.codes
F = ["f_area","footprint_m2","height","floors","n_addr","f_compact","f_rect","f_nvert","f_n_50","f_ma_50","f_n_150","f_ma_150","f_dist_c",
     "hist1953_p","wsf_first_year","wsf_share_settled_1985_150m","ghsl_share_1975","ghsl_share_1990","ghsl_share_2000","ghsl_share_2010","bplan_year",
     "f_subtype","f_subtype_raw","f_res_mean"]+[f"f_res_share_{k}" for k in range(K)]
nr = (b["type"]!="residential").values
kn = b.age_class_basis.str.startswith("known_year").values & b.age_class.notna().values & (b.year_confidence!="low").values
tr = nr & kn
X = b[F].astype(float).values; y = cidx.values[tr].astype(int)
grp = (np.floor(xy[tr,0]/1000)*1000 + np.floor(xy[tr,1]/1000)).astype(int)
src = b.year_source.values[tr]
mono = np.isin(src, ["denkmal_llm","denkmal_text","wikipedia_list"])
def mk(): return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                               categorical_features=[F.index("f_subtype"),F.index("f_subtype_raw")], random_state=0)
oof = np.zeros((tr.sum(),K))
for a, t in GroupKFold(5).split(X[tr], y, grp):
    m = mk().fit(X[tr][a], y[a]); p = np.zeros((len(t),K)); p[:, m.classes_] = m.predict_proba(X[tr][t]); oof[t] = p
pr = oof.argmax(1); pm = oof.max(1)
def rep(mask, name):
    print(f"{name}: n={mask.sum()} acc={np.mean(pr[mask]==y[mask]):.3f} within1={np.mean(abs(pr[mask]-y[mask])<=1):.3f} base(majority <1919)={np.mean(y[mask]==0):.3f}")
    for th in (0.5,0.6,0.7,0.8,0.9):
        s = mask & (pm>=th)
        if s.sum(): print(f"   p>={th}: n={s.sum()} ({s.sum()/mask.sum():.0%}) acc={np.mean(pr[s]==y[s]):.3f} within1={np.mean(abs(pr[s]-y[s])<=1):.3f}")
rep(np.ones(len(y),bool),"all"); rep(mono,"monument-sourced"); rep(~mono,"osm/wikidata/article")
print("pred dist (oof) vs truth:", np.bincount(pr,minlength=K).tolist(), np.bincount(y,minlength=K).tolist())
# predicted distribution for unknown non-res
m = mk().fit(X[tr], y); pu = m.predict_proba(X[nr & ~kn])
print("unknown nonres n=",len(pu)," pred dist:", np.bincount(pu.argmax(1),minlength=K).tolist(), " p>=0.8:", int((pu.max(1)>=0.8).sum()))
# independent check: unknown non-res with strong 1953 evidence
U = nr & ~kn
h = b.hist1953_p.values[U]
for name, mm in [("all-trained", m), ("osm-only-trained", mk().fit(X[tr][~mono], y[~mono]))]:
    pu = mm.predict_proba(X[U]); pc = pu.argmax(1)
    after = h <= 0.1; before = h >= 0.9
    print(name, "pred dist:", np.bincount(pc, minlength=K).tolist())
    print("  among CNN 'after 1953' (n=%d): predicted pre-1950 share %.3f" % (after.sum(), np.mean(pc[after] <= 1)))
    print("  among CNN 'before 1953' (n=%d): predicted post-1950 share %.3f" % (before.sum(), np.mean(pc[before] >= 2)))
print("---- post-1950 only model")
p5 = y >= 2
X5, y5, g5, mono5 = X[tr][p5], y[p5], grp[p5], mono[p5]
oof5 = np.zeros((p5.sum(), K))
for a, t in GroupKFold(5).split(X5, y5, g5):
    mm = mk().fit(X5[a], y5[a]); p = np.zeros((len(t), K)); p[:, mm.classes_] = mm.predict_proba(X5[t]); oof5[t] = p
pr5 = oof5.argmax(1); pm5 = oof5.max(1)
maj = np.bincount(y5).argmax()
for name, mask in [("all", np.ones(len(y5), bool)), ("monument", mono5), ("osm/wd", ~mono5)]:
    print(f"{name}: n={mask.sum()} acc={np.mean(pr5[mask]==y5[mask]):.3f} within1={np.mean(abs(pr5[mask]-y5[mask])<=1):.3f} majority={np.mean(y5[mask]==maj):.3f}")
    for th in (0.5, 0.7, 0.9):
        s = mask & (pm5 >= th)
        if s.sum(): print(f"   p>={th}: n={s.sum()} acc={np.mean(pr5[s]==y5[s]):.3f} within1={np.mean(abs(pr5[s]-y5[s])<=1):.3f}")
