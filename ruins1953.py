"""Ruins on the 1952/53 aerial photos.

In 1952/53 large parts of central Frankfurt were still war ruins: walls without roofs, rubble, cleared lots.
The presence model (hist_presence.py) cannot tell a ruin from an intact building. This script
 1. renders contact sheets of footprints on the 1953 mosaic for manual labelling  (mode "sheets"),
 2. trains a classifier intact / ruin / empty on the manual labels and scores every footprint (mode "train").

Usage:
  python ruins1953.py sheets <input_dir> <buildings_parquet> <sheet_dir> [n_sheets]
  python ruins1953.py train  <input_dir> <buildings_parquet> <labels_csv> <out_parquet>

labels_csv: columns id,label with label in {intact, ruin, empty, unclear}.
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage

T, PX = 500, 1000  # tile size in m and px (0.5 m / px)

def load_buildings(path):
    cols = ["id", "type", "footprint_m2", "hist1953_p", "cell100", "age_class", "age_class_basis", "geometry"]
    b = gpd.read_parquet(path, columns=cols).to_crs("EPSG:25832").reset_index(drop=True)
    c = b.geometry.centroid
    b["xc"], b["yc"] = c.x.values, c.y.values
    bx = b.geometry.bounds
    b["ext"] = np.maximum((bx.maxx - bx.minx).values, (bx.maxy - bx.miny).values)
    return b

class Mosaic:
    """3x3 tile mosaic around a tile key, cached for consecutive buildings of the same tile."""
    def __init__(self, tiles):
        self.tiles, self.key, self.mos = tiles, None, None
    def get(self, cx, cy):
        key = (int(np.floor(cx / T) * T), int(np.floor(cy / T) * T))
        if key != self.key:
            mos = np.zeros((3 * PX, 3 * PX), np.uint8); ok = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    f = self.tiles / f"h_{key[0] + dx * T}_{key[1] + dy * T}.jpg"
                    if f.exists():
                        a = np.asarray(Image.open(f).convert("L"))
                        if a.shape == (PX, PX):
                            mos[(1 - dy) * PX:(2 - dy) * PX, (dx + 1) * PX:(dx + 2) * PX] = a
                            ok = ok or (dx == 0 and dy == 0)
            self.key, self.mos, self.ok = key, mos, ok
            self.x0, self.ytop = key[0] - T, key[1] + 2 * T
        return self

    def cut(self, cx, cy, w):
        """Window of w metres centred on (cx, cy) at 0.5 m/px, or None if outside the mosaic."""
        c1 = int((cx - w / 2 - self.x0) * 2); r1 = int((self.ytop - (cy + w / 2)) * 2); s = int(w * 2)
        if not self.ok or c1 < 0 or r1 < 0 or c1 + s > 3 * PX or r1 + s > 3 * PX:
            return None
        return self.mos[r1:r1 + s, c1:c1 + s]

def poly_px(geom, cx, cy, w, size):
    out = []
    for g in getattr(geom, "geoms", [geom]):
        out.append([((x - (cx - w / 2)) / w * size, ((cy + w / 2) - y) / w * size) for x, y in g.exterior.coords])
    return out

# ------------------------------------------------------------------ sheets
def make_sheets(IN, BPATH, SDIR, n_sheets=28, per=25, cell=160, ncol=5):
    b = load_buildings(BPATH)
    z = pd.read_csv(IN / "zensus/Gebaeude_nach_Baujahr/Zensus2022_Baujahr_JZ_100m-Gitter.csv", sep=";", dtype=str)
    cl = list(z.columns[4:])
    for c in cl:
        z[c] = pd.to_numeric(z[c].str.replace("–", "0"), errors="coerce").fillna(0)
    z = z.rename(columns={z.columns[0]: "cell"}).set_index("cell")
    tot = z[cl].sum(axis=1).replace(0, np.nan)
    b = b.join(pd.DataFrame({"s50": z["a1950bis1959"] / tot, "s19": z["Vor1919"] / tot}), on="cell100")
    cand = b[(b.footprint_m2 >= 40) & (b.hist1953_p >= 0.3)]
    n = n_sheets * per
    # two thirds from old quarters that were partly rebuilt in the 1950s (bombed areas), one third from all
    a = cand[(cand.s50 >= 0.25) & (cand.s19 >= 0.15)].sample(2 * n // 3, random_state=1)
    rest = cand.drop(a.index)
    sel = pd.concat([a, rest.sample(n - len(a), random_state=2)]).sample(frac=1, random_state=3)
    SDIR.mkdir(parents=True, exist_ok=True)
    mos = Mosaic(IN / "hist/tiles")
    font = ImageFont.load_default()
    rows = []
    k = 0
    for sh in range(n_sheets):
        img = Image.new("RGB", (ncol * cell, ncol * cell), (40, 40, 40)); d = ImageDraw.Draw(img)
        for j in range(per):
            r = sel.iloc[k]; k += 1
            w = max(40.0, 1.8 * r.ext)
            a_ = mos.get(r.xc, r.yc).cut(r.xc, r.yc, w)
            if a_ is None:
                continue
            p = ImageOps.autocontrast(Image.fromarray(a_), cutoff=1).resize((cell, cell), Image.BICUBIC).convert("RGB")
            pd_ = ImageDraw.Draw(p)
            for poly in poly_px(r.geometry, r.xc, r.yc, w, cell):
                pd_.line(poly, fill=(255, 40, 40), width=1)
            ox, oy = (j % ncol) * cell, (j // ncol) * cell
            img.paste(p, (ox, oy))
            d.rectangle([ox, oy, ox + 22, oy + 12], fill=(0, 0, 0))
            d.text((ox + 2, oy + 1), str(j), fill=(255, 255, 0), font=font)
            rows.append({"sheet": sh, "pos": j, "id": r.id, "s50": r.s50, "hist1953_p": r.hist1953_p})
        img.save(SDIR / f"sheet_{sh:02d}.png")
    pd.DataFrame(rows).to_csv(SDIR / "index.csv", index=False)
    print("sheets:", n_sheets, "patches:", len(rows))

# ------------------------------------------------------------------ features
def features(b, tiles):
    """Texture statistics inside the footprint (at 0.5 m/px) and in a ring around it."""
    mos = Mosaic(tiles)
    order = np.lexsort((np.floor(b.yc.values / T), np.floor(b.xc.values / T)))
    F = np.full((len(b), 16), np.nan, np.float32)
    for i in order:
        r = b.iloc[i]
        w = max(24.0, r.ext + 12.0)
        a = mos.get(r.xc, r.yc).cut(r.xc, r.yc, w)
        if a is None:
            continue
        a = a.astype(np.float32)
        size = a.shape[0]
        m = Image.new("L", (size, size), 0); d = ImageDraw.Draw(m)
        for poly in poly_px(r.geometry, r.xc, r.yc, w, size):
            d.polygon(poly, fill=1)
        m = np.asarray(m).astype(bool)
        if m.sum() < 20:
            continue
        inner = ndimage.binary_erosion(m, iterations=2)
        if inner.sum() < 10:
            inner = m
        ring = ndimage.binary_dilation(m, iterations=8) & ~m
        gx, gy = ndimage.sobel(a, 0), ndimage.sobel(a, 1)
        g = np.hypot(gx, gy)
        lap = np.abs(ndimage.laplace(ndimage.gaussian_filter(a, 1)))
        lstd = np.sqrt(np.clip(ndimage.uniform_filter(a * a, 5) - ndimage.uniform_filter(a, 5) ** 2, 0, None))
        v = a[inner]
        # shadow: dark pixels in the ring north of the building (sun from the south)
        north = ring.copy(); north[size // 2:, :] = False
        F[i] = [v.mean(), v.std(), np.percentile(v, 10), np.percentile(v, 90),
                g[inner].mean(), g[inner].std(), lap[inner].mean(), lstd[inner].mean(),
                np.median(lstd[inner]), (lstd[inner] > 20).mean(),
                a[ring].mean() if ring.any() else np.nan, a[ring].std() if ring.any() else np.nan,
                (a[north] < 60).mean() if north.any() else np.nan,
                v.mean() - (a[ring].mean() if ring.any() else np.nan),
                g[m & ~inner].mean() if (m & ~inner).any() else np.nan,  # edge strength on the outline
                np.log(m.sum())]
    cols = ["mean", "std", "p10", "p90", "grad", "grad_std", "lap", "lstd", "lstd_med", "lstd_hi",
            "ring_mean", "ring_std", "north_dark", "in_minus_ring", "outline_grad", "log_area"]
    return pd.DataFrame(F, columns=cols, index=b.index)

def train(IN, BPATH, LABELS, OUTF):
    """Binary ruin vs intact (too few 'empty' labels: candidates were sampled among footprints the presence model
    already sees on the photo). Validated (a) by cross-validation on the manual labels and (b) independently:
    among footprints present in 1953, ruins should be more frequent where today's buildings are from the 1950s."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    b = load_buildings(BPATH)
    lab = pd.read_csv(LABELS)
    lab = lab[lab.label.isin(["intact", "ruin"])].drop_duplicates("id")
    print("labels:", lab.label.value_counts().to_dict())
    feat_path = OUTF.with_suffix(".features.parquet")
    if feat_path.exists():
        Fe = pd.read_parquet(feat_path)
    else:
        Fe = features(b, IN / "hist/tiles")
        Fe.insert(0, "id", b.id.values)
        Fe.to_parquet(feat_path)
    X = Fe.set_index("id")
    X["hist1953_p"] = b.set_index("id").hist1953_p
    med = X.median()
    Xf = X.fillna(med)
    Xl = Xf.loc[lab.id].values
    y = (lab.label == "ruin").astype(int).values
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000))
    oof = cross_val_predict(clf, Xl, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    ev = {"manual_labels": {"n": int(len(y)), "ruin": int(y.sum()), "auc": float(roc_auc_score(y, oof)),
                            "accuracy": float(((oof > .5) == y).mean())}}
    for t in (0.5, 0.7, 0.8):
        sel = oof >= t
        ev["manual_labels"][f"p_ge_{t}"] = {"n": int(sel.sum()), "precision": float(y[sel].mean()) if sel.any() else None,
                                           "recall": float((sel & (y == 1)).sum() / max(y.sum(), 1))}
    clf.fit(Xl, y)
    p = clf.predict_proba(Xf.values)[:, 1]
    out = pd.DataFrame({"id": X.index, "ruin1953_p": np.round(p, 3)})
    pos = pd.Series(np.arange(len(out)), index=out.id)
    out.loc[pos.loc[lab.id].values, "ruin1953_p"] = np.round(oof, 3)  # labelled: out-of-fold
    hp = b.set_index("id").hist1953_p.reindex(out.id).values
    out.loc[~(hp >= 0.3), "ruin1953_p"] = np.nan  # only meaningful where a structure is seen on the photo
    out["ruin1953_label"] = out.id.map(lab.set_index("id").label)
    # independent check with Zensus homogeneous cells (>= 90 % one class, >= 3 buildings)
    z = pd.read_csv(IN / "zensus/Gebaeude_nach_Baujahr/Zensus2022_Baujahr_JZ_100m-Gitter.csv", sep=";", dtype=str)
    cl = list(z.columns[4:])
    for c in cl:
        z[c] = pd.to_numeric(z[c].str.replace("–", "0"), errors="coerce").fillna(0)
    z = z.rename(columns={z.columns[0]: "cell"}).set_index("cell")
    cl = [c for c in cl if c != "Insgesamt_Gebaeude"]
    tot = pd.to_numeric(z["Insgesamt_Gebaeude"].astype(str).str.replace("–", "0"), errors="coerce")
    sh = z[cl].div(z[cl].sum(axis=1).replace(0, np.nan), axis=0)
    hom = sh.fillna(-1).idxmax(axis=1).where((sh.max(axis=1) >= 0.9) & (tot >= 3))
    d = b[["id", "type", "footprint_m2", "hist1953_p", "cell100", "age_class", "age_class_basis"]].merge(out, on="id")
    d["hom"] = d.cell100.map(hom)
    d = d[(d["type"] == "residential") & (d.footprint_m2 >= 40) & (d.hist1953_p >= 0.5) & d.ruin1953_label.isna()]
    grp = {}
    for c in ["Vor1919", "a1919bis1949", "a1950bis1959", "a1960bis1969"]:
        g = d[d.hom == c].ruin1953_p
        grp[c] = {"n": int(len(g)), "mean_ruin_p": float(g.mean()) if len(g) else None,
                  "share_p_ge_0.5": float((g >= 0.5).mean()) if len(g) else None}
    t = d[d.hom.isin(["Vor1919", "a1919bis1949", "a1950bis1959"])]
    ev["zensus_homogeneous_cells_present_1953"] = grp
    if len(t) and (t.hom == "a1950bis1959").any():
        ev["zensus_homogeneous_cells_present_1953"]["auc_1950s_vs_pre1950"] = float(
            roc_auc_score(t.hom == "a1950bis1959", t.ruin1953_p))
    k = d[d.age_class_basis.str.startswith("known_year")]
    kk = {}
    for name, cls in [("pre1919", ["<1919"]), ("1919-1949", ["1919-1949"]), ("1950-1959", ["1950-1959"])]:
        g = k[k.age_class.isin(cls)].ruin1953_p
        kk[name] = {"n": int(len(g)), "mean_ruin_p": float(g.mean()) if len(g) else None}
    ev["known_years_present_1953"] = kk
    print(json.dumps(ev, indent=1))
    out.to_parquet(OUTF)
    json.dump(ev, open(OUTF.with_suffix(".eval.json"), "w"), indent=1)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "sheets":
        make_sheets(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 28)
    else:
        train(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
