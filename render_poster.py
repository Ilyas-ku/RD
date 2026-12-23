"""Render a high-resolution poster of the building-age map.

Usage: python render_poster.py <frankfurt_buildings_age.parquet> <out.png> [width_px]

Colours and display year follow make_map_data.py / map/index.html. Default size 4800 x 6000 px (4:5).
"""
import sys

import geopandas as gpd
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

SRC, OUT = sys.argv[1], sys.argv[2]
W = int(sys.argv[3]) if len(sys.argv) > 3 else 4800
H = W * 5 // 4
DPI = 300

BG, NONE, INK, MUT = "#0b1433", "#26315a", "#eef1fb", "#a9b3d6"
STOPS = [(1840, "#8e1a24"), (1900, "#e8452c"), (1930, "#f39c4a"), (1955, "#f7e463"), (1975, "#9be08a"),
         (1995, "#4fc1c6"), (2026, "#8fb4ff")]
Y0, Y1 = STOPS[0][0], STOPS[-1][0]
cmap = LinearSegmentedColormap.from_list("age", [((y - Y0) / (Y1 - Y0), c) for y, c in STOPS])
norm = Normalize(Y0, Y1)

b = gpd.read_parquet(SRC, columns=["year", "age_class_basis", "age_from", "age_to", "geometry"]).to_crs("EPSG:25832")
basis = b.age_class_basis.fillna("none")
lo, hi, yr = (b[c].astype(float).values for c in ("age_from", "age_to", "year"))
open_lo = np.isnan(lo) & ~np.isnan(hi)
disp = np.where(~np.isnan(yr), yr, (lo + hi) / 2)
disp = np.where(open_lo & (hi <= 1859), 1840, disp)
disp = np.where(open_lo & (hi > 1859), 1895, disp)
disp[(basis == "none").values] = np.nan
n_all, n_val = len(b), int(np.isfinite(disp).sum())
n_known = int((basis.str.startswith("known_year") & b.year.notna()).sum())


def rings(geom):
    if geom is None or geom.is_empty:
        return []
    polys = getattr(geom, "geoms", [geom])
    return [np.asarray(p.exterior.coords)[:, :2] for p in polys if p.geom_type == "Polygon"]


verts, cols = [], []
for g, d in zip(b.geometry.values, disp):
    for r in rings(g):
        verts.append(r)
        cols.append(NONE if not np.isfinite(d) else cmap(norm(d)))

plt.rcParams["font.family"] = "DejaVu Sans"
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
s = W / 4800  # text scale

# map area: leave room for the title on top and the legend + credits below
ax = fig.add_axes([0.03, 0.165, 0.94, 0.70], facecolor=BG)
ax.add_collection(PolyCollection(verts, facecolors=cols, edgecolors="none", antialiased=True))
x0, y0, x1, y1 = b.total_bounds
cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
span = max(x1 - x0, (y1 - y0) * (0.94 * W) / (0.70 * H)) * 1.01
ax.set_xlim(cx - span / 2, cx + span / 2)
ax.set_ylim(cy - span / 2 * (0.70 * H) / (0.94 * W), cy + span / 2 * (0.70 * H) / (0.94 * W))
ax.set_aspect("equal")
ax.axis("off")

fig.text(0.05, 0.955, "When was Frankfurt built?", color=INK, fontsize=44 * s, fontweight="bold", va="top")
fig.text(0.05, 0.905,
         f"{n_all:,} buildings, coloured by year of construction. "
         f"Open sources give an exact year for only {n_known:,} of them ({n_known / n_all:.0%});\n"
         "the rest is estimated from open data with machine learning. Dark blue: no estimate.",
         color=MUT, fontsize=15 * s, va="top", linespacing=1.5)

# legend bar
lax = fig.add_axes([0.05, 0.115, 0.90, 0.016])
lax.imshow(np.linspace(0, 1, 512)[None, :], aspect="auto", cmap=cmap, extent=(Y0, Y1, 0, 1))
lax.set_yticks([])
ticks = [1850, 1875, 1900, 1925, 1950, 1975, 2000, 2025]
lax.set_xticks(ticks)
lax.set_xticklabels([str(t) for t in ticks], color=MUT, fontsize=13 * s)
lax.tick_params(length=0, pad=8 * s)
for sp in lax.spines.values():
    sp.set_visible(False)
fig.text(0.05, 0.14, "Year of construction (exact, or middle of the estimated range; 'before 1919' drawn as 1895)",
         color=MUT, fontsize=12 * s)

fig.text(0.05, 0.055,
         "Data: © OpenStreetMap contributors, EUBUCCO v0.2 (ODbL 1.0) · Zensus 2022 © Statistische Ämter des Bundes und der "
         "Länder (dl-de/by-2-0) · ALKIS, LoD2,\naerial photos 1952/53 © HVBG Hessen (dl-zero-de/2.0) · Wikipedia (CC BY-SA 4.0) · "
         "Wikidata (CC0) · Landesamt für Denkmalpflege Hessen · Stadt Frankfurt am Main (Bebauungspläne) ·\n"
         "WSF Evolution © DLR, GHSL © EC JRC (CC BY 4.0). Map data: ODbL 1.0. Estimates are probabilistic, not official records.",
         color=MUT, fontsize=9.5 * s, va="top", linespacing=1.6)

fig.savefig(OUT, dpi=DPI, facecolor=BG)
print(OUT, W, H, "buildings", n_all, "with value", n_val, "known", n_known)
