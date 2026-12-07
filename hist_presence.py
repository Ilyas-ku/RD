"""Step 6: did the building exist on the 1952/53 aerial photos? (Hessen hDOP, flights 16.09.1952 - 03.05.1953)

For every footprint a 64x64 patch (image + rasterised footprint mask) is cut from the historical orthophoto
mosaic; a small CNN is trained to separate buildings built before 1950 from buildings built 1960 or later.
Labels: buildings with a known year (stage 1, excluding low confidence) and residential footprints >= 40 m2
in homogeneous Zensus cells (>= 90 % of the cell in one class, >= 3 buildings). The 1950s are left out
(the photos fall inside that decade). Out-of-fold predictions via 5-fold CV grouped by 1 km block.

Usage: python hist_presence.py <input_dir> <stage1_parquet> <out_parquet>
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from sklearn.model_selection import GroupKFold

IN, STAGE1, OUTF = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
TILES = IN / "hist/tiles"
T, PX = 500, 1000          # tile size in m and px (0.5 m / px)
P = 64                     # patch size in px
MIN_WIN = 32.0             # minimum window in m
torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(4)

b = gpd.read_parquet(STAGE1, columns=["id", "type", "footprint_m2", "age_class", "age_class_basis",
                                      "year_confidence", "cell100", "geometry"]).to_crs("EPSG:25832").reset_index(drop=True)
cen = b.geometry.centroid
bx = b.geometry.bounds
ext = np.maximum((bx.maxx - bx.minx).values, (bx.maxy - bx.miny).values)
win = np.maximum(MIN_WIN, ext * 1.4)
CX, CY = cen.x.values, cen.y.values
GEOMS = list(b.geometry.values)
tx = (np.floor(cen.x / T) * T).astype(int).values
ty = (np.floor(cen.y / T) * T).astype(int).values

# ------------------------------------------------------------------ patches
X = np.zeros((len(b), 2, P, P), dtype=np.uint8)
have = np.zeros(len(b), bool)
cache = {}
def tile(x, y):
    k = (x, y)
    if k not in cache:
        f = TILES / f"h_{x}_{y}.jpg"
        cache[k] = np.asarray(Image.open(f).convert("L")) if f.exists() else None
    return cache[k]

order = np.lexsort((ty, tx))
cur = None
for n, i in enumerate(order):
    key = (tx[i], ty[i])
    if key != cur:
        cache.clear(); cur = key
        # 3x3 mosaic around the tile; row 0 = north
        mos = np.full((3 * PX, 3 * PX), 0, np.uint8); ok = np.zeros((3, 3), bool)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                a = tile(key[0] + dx * T, key[1] + dy * T)
                if a is not None and a.shape == (PX, PX):
                    r0 = (1 - dy) * PX; c0 = (dx + 1) * PX
                    mos[r0:r0 + PX, c0:c0 + PX] = a; ok[1 - dy, dx + 1] = True
        x0, ytop = key[0] - T, key[1] + 2 * T  # mosaic origin (upper-left) in metres
    if not ok[1, 1]:
        continue
    w = win[i]; cx, cy = CX[i], CY[i]
    c1 = int((cx - w / 2 - x0) * 2); r1 = int((ytop - (cy + w / 2)) * 2); s = int(w * 2)
    if c1 < 0 or r1 < 0 or c1 + s > 3 * PX or r1 + s > 3 * PX:
        continue
    img = Image.fromarray(mos[r1:r1 + s, c1:c1 + s]).resize((P, P), Image.BILINEAR)
    X[i, 0] = np.asarray(img)
    m = Image.new("L", (P, P), 0); d = ImageDraw.Draw(m)
    geoms = getattr(GEOMS[i], "geoms", [GEOMS[i]])
    for g in geoms:
        pts = [((px - (cx - w / 2)) / w * P, ((cy + w / 2) - py) / w * P) for px, py in g.exterior.coords]
        d.polygon(pts, fill=255)
    X[i, 1] = np.asarray(m)
    have[i] = True
    if n % 20000 == 0:
        print("patches", n, flush=True)
print("patches with imagery:", int(have.sum()), "of", len(b))

# ------------------------------------------------------------------ labels
def load_z(path):
    z = pd.read_csv(path, sep=";", dtype=str)
    cl = list(z.columns[4:])
    for c in cl:
        z[c] = pd.to_numeric(z[c].str.replace("–", "0"), errors="coerce").fillna(0)
    z["tot"] = pd.to_numeric(z["Insgesamt_Gebaeude"], errors="coerce")
    return z.rename(columns={z.columns[0]: "cell"}).set_index("cell"), cl
z, cl = load_z(IN / "zensus/Gebaeude_nach_Baujahr/Zensus2022_Baujahr_JZ_100m-Gitter.csv")
z = z[z.index.isin(b.cell100)]
share = z[cl].div(z[cl].sum(1).replace(0, np.nan), axis=0)
dom = share.fillna(-1).idxmax(1).where((share.max(1) >= 0.9) & (z.tot >= 3))
PRE = {"Vor1919", "a1919bis1949", "<1919", "1919-1949"}
POST = {"a1960bis1969", "a1970bis1979", "a1980bis1989", "a1990bis1999", "a2000bis2009", "a2010bis2015",
        "a2016undspaeter", "1960-1969", "1970-1979", "1980-1989", "1990-1999", "2000-2009", "2010-2015", ">=2016"}
lab = pd.Series(np.nan, index=b.index)
ps = b.cell100.map(dom)
m = (b["type"] == "residential") & (b.footprint_m2 >= 40) & ps.notna()
lab[m & ps.isin(PRE)] = 1; lab[m & ps.isin(POST)] = 0
known = b.age_class_basis.str.startswith("known_year") & (b.year_confidence != "low")
lab[known & b.age_class.isin(PRE)] = 1; lab[known & b.age_class.isin(POST)] = 0
lab[known & ~b.age_class.isin(PRE | POST)] = np.nan
tr = lab.notna().values & have
print("labelled:", int(tr.sum()), " pre-1950:", int((lab[tr] == 1).sum()), " post-1960:", int((lab[tr] == 0).sum()))

# ------------------------------------------------------------------ model
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(2, 16), blk(16, 32), blk(32, 64), blk(64, 96), nn.AdaptiveAvgPool2d(1))
        self.h = nn.Sequential(nn.Linear(96 + 1, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x, s):
        return self.h(torch.cat([self.f(x).flatten(1), s], 1)).squeeze(1)

scale = torch.tensor(np.log(win / MIN_WIN), dtype=torch.float32)[:, None]
def batches(idx, bs, aug):
    for k in range(0, len(idx), bs):
        j = idx[k:k + bs]
        x = torch.from_numpy(X[j].astype(np.float32) / 255.0)
        x[:, 0] = (x[:, 0] - 0.45) / 0.25
        if aug:
            if np.random.rand() < .5: x = x.flip(3)
            if np.random.rand() < .5: x = x.flip(2)
            x = torch.rot90(x, np.random.randint(4), (2, 3))
        yield j, x, scale[j]

def fit(idx, yv, epochs=8):
    net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * ((len(idx) + 255) // 256))
    pos = yv.mean(); lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    ymap = dict(zip(idx, yv))
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(idx)
        for j, x, s in batches(perm, 256, True):
            loss = lossf(net(x, s), torch.tensor([ymap[t] for t in j], dtype=torch.float32))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net

@torch.no_grad()
def predict(net, idx):
    net.eval(); out = np.zeros(len(idx), np.float32); k = 0
    for j, x, s in batches(idx, 1024, False):
        p = 0
        for r in range(4):  # test-time rotation averaging
            p = p + torch.sigmoid(net(torch.rot90(x, r, (2, 3)), s))
        out[k:k + len(j)] = (p / 4).numpy(); k += len(j)
    return out

idx_tr = np.where(tr)[0]; y_tr = lab.values[idx_tr].astype(np.float32)
groups = (np.floor(cen.x.values[idx_tr] / 1000)).astype(int) * 100000 + (np.floor(cen.y.values[idx_tr] / 1000)).astype(int)
oof = np.zeros(len(idx_tr), np.float32)
rest = np.where(have & ~tr)[0]
pred_rest = np.zeros(len(rest), np.float32)
for f, (a, c) in enumerate(GroupKFold(5).split(idx_tr, y_tr, groups)):
    net = fit(idx_tr[a], y_tr[a])
    oof[c] = predict(net, idx_tr[c])
    pred_rest += predict(net, rest) / 5
    acc = ((oof[c] > .5) == (y_tr[c] > .5)).mean()
    print(f"fold {f}: acc {acc:.3f}", flush=True)

p = np.full(len(b), np.nan, np.float32)
p[idx_tr] = oof; p[rest] = pred_rest
out = pd.DataFrame({"id": b.id, "hist1953_p": np.round(p, 3), "hist_label": lab.values})
out.to_parquet(OUTF)
# evaluation summary
ev = pd.DataFrame({"y": y_tr, "p": oof, "type": b["type"].values[idx_tr], "known": known.values[idx_tr]})
def summ(d):
    if not len(d): return None
    return {"n": int(len(d)), "acc": float(((d.p > .5) == (d.y > .5)).mean()),
            "share_p_ge_0.9": float((d.p >= .9).mean()), "precision_p_ge_0.9": float(d[d.p >= .9].y.mean()) if (d.p >= .9).any() else None,
            "share_p_le_0.1": float((d.p <= .1).mean()), "precision_p_le_0.1": float(1 - d[d.p <= .1].y.mean()) if (d.p <= .1).any() else None}
import json
res = {"all": summ(ev), "known_years": summ(ev[ev.known]), "known_non_residential": summ(ev[ev.known & (ev.type != "residential")]),
       "pseudo_residential": summ(ev[~ev.known])}
print(json.dumps(res, indent=1))
json.dump(res, open(OUTF.with_suffix(".eval.json"), "w"), indent=1)
