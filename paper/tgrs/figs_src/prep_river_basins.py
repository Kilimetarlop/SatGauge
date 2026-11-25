"""River basins of the study-area map from HydroBASINS level 5 (Lehner and Grill, 2013; derived from 15" HydroSHEDS):
for each basin, the unit at the official outlet whose upstream area is closest to the official basin area is found,
and every unit draining to it is collected. The Huai River basin, whose two systems reach the Yangtze and the sea
through several engineered outlets, joins the Huai system above Hongze Lake, the Yishusi system, and the plain units
between them; it is checked against the official extent.
Reference areas, used here as a check: Songhua 556 800 km2, Huai about 270 000 km2 (Huai system 190 000,
Yishusi 80 000), Xijiang 353 100 km2, Minjiang 135 881 km2, Hanjiang 159 000 km2, Yellow River 813 400 km2 including
the 46 500-km2 Ordos endorheic area, which HydroSHEDS does not route to the river.
Endorheic units (ENDO > 0) hang on the river trees through virtual links; only the Ordos sink inside the Yellow River
bend belongs to a basin here, and the others (Alxa Plateau, Qinghai Lake), 126 500 km2, are left out (2026-11-25).
The Huai River basin also takes the coastal rivers from Lianyungang to Rizhao, cut from the Lianyungang-Qingdao coastal
unit with 15" flow directions by prep_huai_coast.py (figs_data/catchments/huai_coast_15s.geojson), and
prep_huai_map.py then fits the outline to the extent of the basin map (huai_basin.geojson, drawn on the maps).
Writes figs_data/catchments/river_basins_lev05.json (unit ids, areas, bounds)."""
import json
import os
import sys

import cartopy.io.shapereader as shpreader
import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "figs_data")
SHP = os.path.join(DATA, "hydrobasins", "hybas_as_lev05_v1c")
BASINS = [("Songhua", (132.45, 47.65), 556800), ("Xijiang", (112.83, 23.17), 353100),
          ("Minjiang", (104.62, 28.78), 135881), ("Hanjiang", (114.28, 30.57), 159000),
          ("Yellow River", (118.95, 37.75), 813400 - 46500), ("Huai system", (118.55, 33.25), 158000)]
KEEP_ENDO = {4050051600}                          # the Ordos endorheic sink inside the Yellow River bend
COAST = os.path.join(DATA, "catchments", "huai_coast_15s.geojson")


def main():
    rd = shpreader.Reader(os.path.join(SHP, [f for f in os.listdir(SHP) if f.endswith(".shp")][0]))
    U = {}
    for r in rd.records():
        a = r.attributes
        U[int(a["HYBAS_ID"])] = dict(down=int(a["NEXT_DOWN"]), sub=float(a["SUB_AREA"]), up=float(a["UP_AREA"]),
                                      endo=int(a["ENDO"]), geom=r.geometry)
    kids = {}
    for k, u in U.items():
        kids.setdefault(u["down"], []).append(k)

    def upstream(k, skipped=None):
        """Every unit draining to k; an endorheic unit and its tree are skipped unless listed in KEEP_ENDO."""
        out, stack = [], [k]
        while stack:
            x = stack.pop()
            if U[x]["endo"] and x not in KEEP_ENDO and x != k:
                if skipped is not None:
                    skipped.append(x)
                continue
            out.append(x)
            stack += kids.get(x, [])
        return out

    res = {}
    for name, (lo, la), target in BASINS:
        pt = Point(lo, la)
        cand = [k for k, u in U.items() if u["geom"].distance(pt) < 0.7]
        best = min(cand, key=lambda k: abs(U[k]["up"] - target))
        skipped = []
        ids = upstream(best, skipped)
        if skipped:
            print(f"{name}: {len(skipped)} endorheic units left out, {sum(U[k]['sub'] for k in skipped):.0f} km2 "
                  f"(kept: {[k for k in ids if U[k]['endo']]})")
        area = sum(U[k]["sub"] for k in ids)
        geom = unary_union([U[k]["geom"] for k in ids])
        res[name] = dict(outlet_unit=best, units=ids, area_km2=round(area), official_km2=target,
                         bounds=[round(v, 2) for v in geom.bounds])
        print(f"{name:13s} unit {best} up {U[best]['up']:9.0f} | {len(ids):4d} units {area:9.0f} km2 vs {target:7d} "
              f"({100 * (area / target - 1):+5.1f}%) bounds {[round(v, 1) for v in geom.bounds]}")
    # the curated Huai River basin of the study-area figure (Huai system, Yishusi, and the plain between)
    cat = np.load(os.path.join(DATA, "catchments", "huai_catchments_15s.npz"))
    sys.path.insert(0, HERE)
    import fig_study_area as FSA
    keep = set(cat["huai_units"].tolist()) | set(FSA.HUAI_EXTRA)
    area = sum(U[k]["sub"] for k in keep if k in U)
    geom = unary_union([U[k]["geom"] for k in keep if k in U])
    print(f"Huai (curated) {len(keep)} units {area:9.0f} km2 vs 270000 ({100 * (area / 270000 - 1):+5.1f}%) "
          f"bounds {[round(v, 1) for v in geom.bounds]}  (official extent 111.9-121.4 E, 30.9-36.6 N)")
    # the coastal plain that drains straight to the Yellow Sea between the Yangtze and the Yishusi outlets belongs to
    # the official Huai River basin; add every coastal outlet tree there that is outside the Yangtze and Yellow River
    yangtze = set(upstream(min([k for k, u in U.items() if u["geom"].distance(Point(121.8, 31.4)) < 0.8],
                               key=lambda k: -U[k]["up"])))
    yellow = set(res["Yellow River"]["units"])
    added = []
    for k, u in U.items():
        if u["down"] != 0 or k in keep or k in yangtze or k in yellow:
            continue
        c = u["geom"].representative_point()
        if 118.5 <= c.x <= 121.6 and 32.0 <= c.y <= 35.0:
            tree = [x for x in upstream(k) if x not in keep and x not in yangtze and x not in yellow]
            if sum(U[x]['sub'] for x in tree) > 30000:                # a large river mouth, not the coastal plain
                continue
            added += tree
            print(f"   coastal outlet {k}: {sum(U[x]['sub'] for x in tree):7.0f} km2 at {c.x:.2f} E {c.y:.2f} N")
    full = keep | set(added)
    area = sum(U[k]["sub"] for k in full if k in U)
    geom = unary_union([U[k]["geom"] for k in full if k in U])
    print(f"Huai (with coast) {len(full)} units {area:9.0f} km2 vs 270000 ({100 * (area / 270000 - 1):+5.1f}%) "
          f"bounds {[round(v, 1) for v in geom.bounds]}")
    # the coastal rivers from Lianyungang to Rizhao (prep_huai_coast.py), then the clip at the Rutai canal, as drawn
    from pyproj import Geod
    from shapely.geometry import box, mapping, shape
    coast = shape(json.load(open(COAST))["geometry"])
    geom = unary_union([geom, coast]).buffer(0).difference(box(120.4, 30.0, 123.5, 32.25))
    area = abs(Geod(ellps="WGS84").geometry_area_perimeter(geom)[0]) / 1e6
    print(f"Huai (drawn: with the Lianyungang-Rizhao coast, clipped at the Rutai canal) {area:9.0f} km2 vs 270000 "
          f"({100 * (area / 270000 - 1):+5.1f}%) bounds {[round(v, 2) for v in geom.bounds]}")
    json.dump({"type": "Feature", "properties": {"area_km2": round(area)}, "geometry": mapping(geom)},
              open(os.path.join(DATA, "catchments", "huai_base_15s.geojson"), "w"))
    # the outline drawn on the maps is this base outline fitted to the extent of the basin map (prep_huai_map.py)
    res["Huai"] = dict(units=sorted(full), base_geojson="huai_base_15s.geojson", outline_geojson="huai_basin.geojson",
                       area_km2=round(area), official_km2=270000, bounds=[round(v, 2) for v in geom.bounds])
    os.makedirs(os.path.join(DATA, "catchments"), exist_ok=True)
    json.dump(res, open(os.path.join(DATA, "catchments", "river_basins_lev05.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
