"""Coastal rivers of the Huai River basin between Lianyungang and Rizhao (the Ri-Gan coastal zone of the Yishusi system),
cut from HydroBASINS level-5 unit 4050008070 with HydroSHEDS 15" flow directions (run with python -I).

HydroBASINS level 5 merges the coast from Lianyungang to Qingdao into one 43 500-km2 unit, so the Huai outline of the
maps missed Lianyungang, Ganyu and Rizhao. Every 15" pixel of that unit is followed downstream to the sea; the rivers
whose mouths lie south of LAT_N (35.55 N, where the official basin boundary reaches the coast north of Rizhao) belong
to the Huai River basin, and those farther north to the Shandong Peninsula coast.
argv: hydrosheds_dir hydrobasins_lev05_dir out_geojson [--list]
"""
import json
import os
import sys

import numpy as np
import rasterio
import rasterio.features
import shapefile
from pyproj import Geod
from rasterio.windows import from_bounds
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

UNIT = 4050008070
LAT_N = 35.55
STEP = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}

hs_dir, hb_dir, out = sys.argv[1:4]
listing = "--list" in sys.argv
shp = [f for f in os.listdir(hb_dir) if f.endswith(".shp")][0]
rd = shapefile.Reader(os.path.join(hb_dir, shp))
idx = [f[0] for f in rd.fields[1:]].index("HYBAS_ID")
unit = None
for sr, rec in zip(rd.iterShapes(), rd.iterRecords()):
    if int(rec[idx]) == UNIT:
        unit = shape(sr.__geo_interface__).buffer(0)
        break
x0, y0, x1, y1 = unit.bounds
with rasterio.open(f"zip://{os.path.join(hs_dir, 'hyd_as_dir_15s.zip')}!/hyd_as_dir_15s.tif") as ds:
    win = from_bounds(x0 - 0.05, y0 - 0.05, x1 + 0.05, y1 + 0.05, transform=ds.transform)
    D = ds.read(1, window=win).astype(np.int32)
    tr = ds.window_transform(win)
h, w = D.shape
inside = rasterio.features.rasterize([(mapping(unit), 1)], out_shape=(h, w), transform=tr, fill=0).astype(bool)
lat = tr.f + tr.e * (np.arange(h) + 0.5)
lon = tr.c + tr.a * (np.arange(w) + 0.5)

# label every pixel of the unit by the pixel where it leaves the unit (its river mouth)
mouth = -np.ones((h, w), dtype=np.int64)
for i0, j0 in zip(*np.nonzero(inside)):
    if mouth[i0, j0] >= 0:
        continue
    path, i, j = [], i0, j0
    while True:
        if mouth[i, j] >= 0:
            m = mouth[i, j]
            break
        path.append((i, j))
        st = STEP.get(int(D[i, j]))
        ni, nj = (i + st[0], j + st[1]) if st else (-1, -1)
        if st is None or not (0 <= ni < h and 0 <= nj < w) or not inside[ni, nj]:
            m = i * w + j
            break
        i, j = ni, nj
    for p in path:
        mouth[p] = m

geod = Geod(ellps="WGS84")
res = abs(tr.a)
band = np.array([abs(geod.polygon_area_perimeter([0, res, res, 0], [la - res / 2, la - res / 2, la + res / 2,
                                                                     la + res / 2])[0]) for la in lat]) / 1e6
ids, inv = np.unique(mouth[inside], return_inverse=True)
areas = np.bincount(inv, weights=np.broadcast_to(band[:, None], (h, w))[inside])
mlat, mlon = lat[ids // w], lon[ids % w]
keep_mouths = set(ids[mlat <= LAT_N].tolist())
if listing:
    order = np.argsort(-areas)
    for k in order[:40]:
        print(f"mouth {mlon[k]:.3f} E {mlat[k]:.3f} N  {areas[k]:8.0f} km2  {'Huai' if mlat[k] <= LAT_N else 'peninsula'}")
sel = inside & np.isin(mouth, list(keep_mouths))
polys = [shape(g) for g, v in rasterio.features.shapes(sel.astype(np.uint8), mask=sel, transform=tr) if v == 1]
# keep the unit's own edges (so the union with the neighbouring HydroBASINS units leaves no seam): only the divide
# toward the peninsula rivers comes from the raster; islands under MIN_PART km2 are dropped
EPS, MIN_PART = 0.003, 20.0
geom = unit.intersection(unary_union(polys).buffer(EPS)).buffer(0)
parts = [p for p in getattr(geom, "geoms", [geom]) if abs(geod.geometry_area_perimeter(p)[0]) / 1e6 >= MIN_PART]
print(f"parts kept {len(parts)} of {len(getattr(geom, 'geoms', [geom]))}")
geom = unary_union(parts)
area = abs(geod.geometry_area_perimeter(geom)[0]) / 1e6
print(f"unit {UNIT}: {float(np.broadcast_to(band[:, None], (h, w))[inside].sum()):.0f} km2; Huai coastal rivers south of "
      f"{LAT_N} N: {area:.0f} km2, bounds {[round(v, 3) for v in geom.bounds]}")
json.dump({"type": "Feature", "properties": {"unit": UNIT, "lat_n": LAT_N, "area_km2": round(area)},
           "geometry": mapping(geom)}, open(out, "w"))
print("wrote", out)
