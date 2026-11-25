"""Fit the Huai River basin outline of the maps to the extent of a basin map (run with python -I).

The map is a plate-carree raster (174.5 px per degree, frame ticks every 2 degrees). Its boundary line is digitized at
the line centre: the white exterior is flooded, and the line centre lies HALF px inside the outer edge of the line. HydroBASINS and the 15" divides agree with the map within its line width over
the hills, so the outline keeps their lines there; only the parts of the map extent that differ by more than MIN_PART
km2 (the Yellow River dike near Heze and Zhengzhou, the canals near Yangzhou and Taizhou, the Jiangsu coast) follow the
map. argv: map_png base_outline_geojson out_geojson [report_png]
"""
import json
import sys

import numpy as np
from PIL import Image
from pyproj import Geod
from scipy import ndimage
from shapely.geometry import Polygon, box, mapping, shape
from shapely.ops import unary_union

X0, Y0, K = 229.5, 316.5, 174.5                     # px of 112 E, px of 36 N, px per degree (frame ticks)
FRAME = (67, 1234, 72, 1879)                        # rows and columns inside the frame line
SEED_OUT, SEED_IN = (1100, 1800), (900, 1200)       # a white pixel outside and a pixel inside the basin
HALF, MIN_PART, SMOOTH = 3.5, 50.0, 0.005
geod = Geod(ellps="WGS84")


def km2(g):
    return abs(geod.geometry_area_perimeter(g)[0]) / 1e6


def disk(r):
    return np.hypot(*np.ogrid[-r:r + 1, -r:r + 1]) <= r


# lon-lat boxes where a label or a reservoir icon lies across the boundary line; the base outline holds inside them
LABELS = ((119.46, 119.72, 35.46, 35.66), (119.40, 119.62, 34.62, 34.78), (114.42, 114.72, 34.84, 34.94),
          (120.22, 120.44, 34.12, 34.34), (116.48, 116.82, 31.57, 31.75), (113.62, 113.90, 31.78, 32.08))


def digitize(png):
    """Flood the white exterior; the basin area ends at the outer edge of the boundary line. Thin strokes of labels
    outside the line fall to the opening."""
    im = np.asarray(Image.open(png).convert("RGB")).astype(int)
    white = im.min(2) > 243
    r0, r1, c0, c1 = FRAME
    white[:r0] = white[r1:] = False
    white[:, :c0] = white[:, c1:] = False
    lab, _ = ndimage.label(white)
    basin = ~(lab == lab[SEED_OUT])
    basin[:r0] = basin[r1:] = False
    basin[:, :c0] = basin[:, c1:] = False
    basin = ndimage.binary_opening(basin, structure=disk(5))
    lab, _ = ndimage.label(basin)
    basin = ndimage.binary_fill_holes(lab == lab[SEED_IN])
    dist = ndimage.distance_transform_edt(basin) - ndimage.distance_transform_edt(~basin)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cs = plt.contour(ndimage.gaussian_filter(dist, 1.0), levels=[HALF])
    polys = [Polygon([(112 + (x - X0) / K, 36 - (y - Y0) / K) for x, y in s]).buffer(0)
             for s in cs.allsegs[0] if len(s) > 50]
    plt.close("all")
    return max(polys, key=lambda q: q.area).simplify(0.0015), im


def main():
    png, base, out = sys.argv[1:4]
    m, im = digitize(png)
    h = shape(json.load(open(base))["geometry"]).buffer(0)
    for x0, x1, y0, y1 in LABELS:
        w = box(x0, y0, x1, y1)
        m = m.difference(w).union(h.intersection(w)).buffer(0)
    m = max(getattr(m, "geoms", [m]), key=lambda q: q.area)
    m = Polygon(m.exterior)
    print(f"map extent {km2(m):,.0f} km2, base outline {km2(h):,.0f} km2, "
          f"IoU {km2(m.intersection(h)) / km2(m.union(h)):.4f}")
    g = h
    for nm, d, add in (("added", m.difference(h), True), ("removed", h.difference(m), False)):
        parts = sorted(getattr(d, "geoms", [d]), key=lambda q: -q.area)
        for q in parts:
            c = q.representative_point()
            if km2(q) > 25:
                print(f"   {nm if km2(q) >= MIN_PART else 'kept as is'}: {km2(q):6,.0f} km2 at {c.x:.2f} E {c.y:.2f} N "
                      f"bounds {[round(v, 2) for v in q.bounds]}")
            if km2(q) >= MIN_PART:
                g = g.union(q.buffer(0.002)) if add else g.difference(q)
    # the thin joins at the edges of the patches: close and open by SMOOTH degrees (about 0.5 km)
    g = g.buffer(SMOOTH).buffer(-2 * SMOOTH).buffer(SMOOTH).buffer(0)
    parts = sorted(getattr(g, "geoms", [g]), key=lambda q: -q.area)
    g = Polygon(parts[0].exterior, [r for r in parts[0].interiors if km2(Polygon(r)) > 200])
    g = g.simplify(0.001).buffer(0)
    print(f"fitted outline {km2(g):,.0f} km2, IoU with the map {km2(m.intersection(g)) / km2(m.union(g)):.4f}, bounds "
          f"{[round(v, 3) for v in g.bounds]}, parts dropped {len(parts) - 1}")
    d = m.boundary.intersection(g.buffer(0.1))
    hd = max(m.boundary.hausdorff_distance(g.boundary), 0)
    pts = [g.boundary.distance(p) * 100 for p in [m.boundary.interpolate(t, normalized=True) for t in np.linspace(0, 1, 3000)]]
    print(f"distance of the map line to the fitted outline (km, about): median {np.median(pts):.1f}, 95% {np.quantile(pts, .95):.1f}, max {max(pts):.1f}")
    far = [(p.x, p.y, d) for p, d in zip([m.boundary.interpolate(t, normalized=True) for t in np.linspace(0, 1, 3000)], pts) if d > 3.5]
    seen = []
    for x, y, d in sorted(far, key=lambda r: -r[2]):
        if all((x - a) ** 2 + (y - b) ** 2 > 0.04 for a, b in seen):
            seen.append((x, y))
            print(f'   map line {d:.1f} km from the outline near {x:.2f} E {y:.2f} N')
    json.dump({"type": "Feature", "properties": {"area_km2": round(km2(g)), "map_extent_km2": round(km2(m))},
               "geometry": mapping(g)}, open(out, "w"))
    json.dump({"type": "Feature", "properties": {}, "geometry": mapping(m)}, open(out.replace(".geojson", "_map.geojson"), "w"))
    if len(sys.argv) > 4:
        import matplotlib.pyplot as plt
        H, W = im.shape[:2]
        fig, ax = plt.subplots(figsize=(13, 8.7))
        ax.imshow(im.astype(np.uint8), extent=[112 + (-X0 - .5) / K, 112 + (W - .5 - X0) / K, 36 - (H - .5 - Y0) / K,
                                               36 - (-Y0 - .5) / K])
        ax.plot(*g.exterior.xy, color="red", lw=1.5)
        ax.plot(*m.exterior.xy, color="black", lw=0.7, ls="--")
        ax.set_xlim(111.7, 121.7)
        ax.set_ylim(30.7, 36.6)
        fig.savefig(sys.argv[4], dpi=140, bbox_inches="tight")


if __name__ == "__main__":
    main()
