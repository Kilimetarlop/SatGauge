"""Basin checks and 15-arc-s catchments for the maps (run with python -I; paths as arguments).

1. Huai gauge catchments (Wangjiaba, Bantai, Lutaizi) from HydroSHEDS 15" flow directions, outlet snapped to the
   largest accumulation within radius r (r chosen by the closest match to the official area), as in
   scripts/build_flow_stations.py.
2. Danjiangkou mask (HydroFM, 15") area and its overlap with the 167-cell grid.
3. HydroBASINS level-5 units of the Huai River basin: which units hold reference points, and the area of unions.
argv: hydrosheds_dir hydrofm_basins_npz grid_cache_dir hydrobasins_dir out_npz
"""
import os
import sys
from collections import deque

import numpy as np
import rasterio
import shapefile
from rasterio.windows import from_bounds
from shapely.geometry import Point, shape
from shapely.ops import unary_union

hs_dir, hfm_npz, gc_dir, hb_dir, out_npz = sys.argv[1:6]
STEP = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
RADII = (0.01, 0.02, 0.05, 0.08)
R_E = 6371.0072


def cell_km2(lat, res):
    h = np.deg2rad(res) / 2
    return R_E * R_E * np.deg2rad(res) * (np.sin(np.deg2rad(lat) + h) - np.sin(np.deg2rad(lat) - h))


bounds = (110.0, 30.0, 120.5, 36.5)                     # lon_min, lat_min, lon_max, lat_max
with rasterio.open(f"zip://{os.path.join(hs_dir, 'hyd_as_dir_15s.zip')}!/hyd_as_dir_15s.tif") as ds:
    win = from_bounds(*bounds, transform=ds.transform)
    D = ds.read(1, window=win).astype(np.int32)
    tr = ds.window_transform(win)
h, w = D.shape
res = tr.a
lon = tr.c + res * (np.arange(w) + 0.5)
lat = tr.f + tr.e * (np.arange(h) + 0.5)
print("window", D.shape, "res", res, "lat", lat[0], lat[-1])
# reverse adjacency: for every cell, the cells that drain into it
down = np.full(h * w, -1, dtype=np.int64)
rr, cc = np.divmod(np.arange(h * w), w)
dflat = D.ravel()
for code, (dr, dc) in STEP.items():
    sel = dflat == code
    r2, c2 = rr[sel] + dr, cc[sel] + dc
    ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
    idx = np.nonzero(sel)[0][ok]
    down[idx] = r2[ok] * w + c2[ok]
order = np.argsort(down)
starts = np.searchsorted(down[order], np.arange(h * w))
ends = np.searchsorted(down[order], np.arange(h * w), side="right")


def upstream(o):
    m = np.zeros(h * w, bool)
    m[o] = True
    q = deque([o])
    while q:
        k = q.popleft()
        for u in order[starts[k]:ends[k]]:
            if not m[u]:
                m[u] = True
                q.append(u)
    return m.reshape(h, w)


km2 = cell_km2(lat, res)[:, None] * np.ones((1, w))
# upstream area (km2) inside the window by topological accumulation (the accumulation file of the archive is corrupt)
acc = km2.ravel().copy()
indeg = np.bincount(down[down >= 0], minlength=h * w)
q = deque(np.nonzero(indeg == 0)[0].tolist())
while q:
    k = q.popleft()
    d = down[k]
    if d >= 0:
        acc[d] += acc[k]
        indeg[d] -= 1
        if indeg[d] == 0:
            q.append(d)
A = acc.reshape(h, w)
stations = {"Wangjiaba": (32.433, 115.600, 30630.0), "Bantai": (32.717, 115.067, 11280.0), "Lutaizi": (32.567, 116.633, 88630.0)}
masks = {}
for nm, (la, lo, area) in stations.items():
    best = None
    for r in RADII:
        sel = (np.abs(lat - la) <= r)[:, None] & (np.abs(lon - lo) <= r)[None, :]
        k = np.argmax(np.where(sel, A, -1))
        m = upstream(k)
        a = float(km2[m].sum())
        if best is None or abs(a - area) < abs(best[1] - area):
            best = (m, a, r, k)
    masks[nm] = best[0]
    i, j = divmod(best[3], w)
    print(f"{nm}: delineated {best[1]:.0f} km2 vs official {area:.0f} ({100 * (best[1] / area - 1):+.1f}%), r={best[2]},"
          f" outlet {lat[i]:.4f} N {lon[j]:.4f} E")

# Danjiangkou mask and the 167-cell grid
b = np.load(hfm_npz)
dl, dn, dm = b["lat"].astype(float), b["lon"].astype(float), b["mask_danjiangkou"].astype(bool)
dres = abs(float(dn[1] - dn[0]))
darea = float((cell_km2(dl, dres)[:, None] * dm).sum())
print(f"Danjiangkou mask: {darea:.0f} km2 (official 95 200), res {dres:.5f}")
hm = np.load(os.path.join(gc_dir, "mask.npy")).astype(bool)
gla, glo = np.load(os.path.join(gc_dir, "lat_vals.npy")), np.load(os.path.join(gc_dir, "lon_vals.npy"))
frac = np.zeros(hm.shape)
for i_, la_ in enumerate(gla):
    rs = np.abs(dl - la_) < 0.125
    for j_, lo_ in enumerate(glo):
        cs = np.abs(dn - lo_) < 0.125
        frac[i_, j_] = dm[np.ix_(rs, cs)].mean() if rs.any() and cs.any() else 0.0
print(f"167-cell grid: {hm.sum()} cells; cells with Danjiangkou share >= 0.5: {(frac >= 0.5).sum()};"
      f" grid cells with share < 0.5: {(hm & (frac < 0.5)).sum()}; basin cells (>=0.5) outside grid: {((frac >= 0.5) & ~hm).sum()}")
print("   mean share of grid cells:", round(float(frac[hm].mean()), 3), " cells with share 0:", int((hm & (frac == 0)).sum()))

# HydroBASINS level 5
p = os.path.join(hb_dir, "hybas_as_lev05_v1c")
rd = shapefile.Reader(os.path.join(p, [f for f in os.listdir(p) if f.endswith(".shp")][0]))
nn = [f[0] for f in rd.fields[1:]]
units = {}
for rec, sh in zip(rd.records(), rd.shapes()):
    bb = sh.bbox
    if bb[2] < 108 or bb[0] > 123 or bb[3] < 29 or bb[1] > 38:
        continue
    d = dict(zip(nn, rec))
    units[d["HYBAS_ID"]] = (d, shape(sh.__geo_interface__))
pts = {"Jining": (116.59, 35.41), "Nansi Lake": (116.95, 34.95), "Pizhou": (117.96, 34.31), "Shuyang": (118.77, 34.13),
       "Lianyungang": (119.20, 34.60), "Huaian": (119.02, 33.61), "Yancheng": (120.15, 33.35), "Gaoyou": (119.45, 32.78),
       "Taizhou": (119.92, 32.46), "Rizhao (outside)": (119.50, 35.40), "Qingdao (outside)": (120.38, 36.07),
       "Zhengzhou (Yellow, outside)": (113.65, 34.75), "Hefei (Chao, outside)": (117.23, 31.82)}
for k, (x, y) in pts.items():
    hit = [(i, round(d["SUB_AREA"]), round(d["UP_AREA"]), d["NEXT_DOWN"]) for i, (d, g) in units.items() if g.contains(Point(x, y))]
    print(f"   {k:28s} -> {hit}")
# Huai main system above the outlet unit 4050694190: all units draining into it
up = {4050694190}
changed = True
while changed:
    changed = False
    for i, (d, g) in units.items():
        if d["NEXT_DOWN"] in up and i not in up:
            up.add(i)
            changed = True
main = unary_union([units[i][1] for i in up])
amain = sum(units[i][0]["SUB_AREA"] for i in up)
print(f"Huai above unit 4050694190: {len(up)} units, {amain:.0f} km2, bounds {[round(v, 2) for v in main.bounds]}")
np.savez_compressed(out_npz, lat=lat, lon=lon, **{f"mask_{k.lower()}": v for k, v in masks.items()},
                    huai_units=np.array(sorted(up), dtype=np.int64))
print("saved", out_npz)
