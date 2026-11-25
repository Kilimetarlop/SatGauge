"""Paper B study area (Fig. 1), in paper B's own map style (author review 2026-11-21: "两个论文的图太相似了，你做出差异化";
paper A keeps the relief map with the enlarged two-basin inset).

a  China in an Albers equal-area conic projection with national boundaries in the Chinese worldview (Natural Earth 10 m
   admin-0, China point of view; Taiwan, Hong Kong, and Macao part of China), the South China Sea islands inset with the
   maritime indicator line, and the mean annual precipitation of the gauge analysis over 1961-1998 (fit-span years
   only; CN05.1 national corpus via prep_climate_b.py) in five isohyet classes. The cells are clipped to the national
   boundary: land slivers between cell centres and the boundary take the nearest cell (display only); land without any
   cell of the gauge analysis (Taiwan, the islands) is grey, never filled. Over it: the six river basins of the grids
   (HydroBASINS level 5, prep_river_basins.py), the Danjiangkou basin above the dam (HydroSHEDS 15"), the eight grids,
   and the four river gauges.
b  Climate space: mean annual precipitation against mean temperature, every cell of the gauge analysis (grey dots) over
   the isohyet classes of a, and the cells of each grid as a one-standard-deviation covariance ellipse in (log
   precipitation, temperature).
Downloaded data are read only; run with python -I.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cartopy.crs as ccrs                      # noqa: E402
import cartopy.io.shapereader as shpreader      # noqa: E402
import matplotlib.patches as mpatches           # noqa: E402
import matplotlib.patheffects as pe             # noqa: E402
import matplotlib.pyplot as plt                 # noqa: E402
import numpy as np                              # noqa: E402
import shapely                                  # noqa: E402
from cartopy.mpl.path import shapely_to_path    # noqa: E402
from matplotlib.path import Path                # noqa: E402
from scipy import ndimage                       # noqa: E402
from shapely.ops import unary_union             # noqa: E402

import style_b as S                             # noqa: E402
import nature_style as N                        # noqa: E402

HFM = os.path.abspath(os.path.join(S.ROOT, "..", "HydroFM"))
PC = ccrs.PlateCarree()
ALB = ccrs.AlbersEqualArea(central_longitude=105, central_latitude=35, standard_parallels=(25, 47))
NE_CHN = os.path.join(S.DATA_A, "ne_chn")
REGIONS = {"hanjiang": (34.25, 106.0), "huaihe": (34.75, 113.0), "huaiup": (33.75, 111.75), "xijiang": (25.25, 106.0),
           "loess": (37.75, 106.0), "minjiang": (31.25, 102.5), "songhua": (47.75, 124.0)}
GAUGES = {"Baihe": (32.82, 110.10), "Wangjiaba": (32.433, 115.600), "Bantai": (32.717, 115.067), "Lutaizi": (32.567, 116.633)}
LABELS = {"songhua": (126.9, 48.55, "center", None, "Songhua"),
          "loess": (104.9, 36.6, "right", None, "Loess Plateau"),
          "hanjiang": (101.0, 33.75, "right", (105.9, 33.1), "Hanjiang,\nDanjiangkou basin"),
          "minjiang": (101.7, 29.6, "right", None, "Minjiang"),
          "xijiang": (105.3, 23.9, "right", None, "Xijiang"),
          "huaihe": (121.3, 35.6, "left", (118.9, 34.5), "Huaihe"),
          "huaiup": (121.3, 32.0, "left", (117.6, 31.1), "Upper Huaihe")}   # above the inset
BASIN_EDGE = "#262626"
NODATA = "#D4D4D4"
HALO = [pe.Stroke(linewidth=1.3, foreground="white"), pe.Normal()]


def rect_xy(lat_top, lon_left, n=40):
    x0, x1, y0, y1 = lon_left - 0.125, lon_left + 5.875, lat_top - 2.875, lat_top + 0.125
    xs = np.r_[np.linspace(x0, x1, n), np.full(n, x1), np.linspace(x1, x0, n), np.full(n, x0)]
    ys = np.r_[np.full(n, y0), np.linspace(y0, y1, n), np.full(n, y1), np.linspace(y1, y0, n)]
    return xs, ys


def countries():
    rd = shpreader.Reader(os.path.join(NE_CHN, "ne_10m_admin_0_countries_chn", "ne_10m_admin_0_countries_chn.shp"))
    china, others = [], []
    for r in rd.records():
        (china if r.attributes.get("ADM0_A3") in ("CHN", "HKG", "MAC") else others).append(r.geometry)
    return unary_union(china), others


def dash_line():
    rd = shpreader.Reader(os.path.join(NE_CHN, "ne_10m_admin_0_boundary_lines_maritime_indicator_chn",
                                       "ne_10m_admin_0_boundary_lines_maritime_indicator_chn.shp"))
    return [r.geometry for r in rd.records()]


def river_basins():
    """River basins of the grids from HydroBASINS level 5 (prep_river_basins.py), as on the map of paper A; the Huai
    River basin takes the Lianyungang-Rizhao coastal rivers (prep_huai_coast.py) and is clipped at the Rutai canal
    (32.25 N) east of 120.4 E."""
    import json
    from shapely.geometry import box, shape
    p = os.path.join(S.DATA_A, "hydrobasins", "hybas_as_lev05_v1c")
    rd = shpreader.Reader(os.path.join(p, [f for f in os.listdir(p) if f.endswith(".shp")][0]))
    G = {int(r.attributes["HYBAS_ID"]): r.geometry for r in rd.records()}
    spec = json.load(open(os.path.join(S.DATA_A, "catchments", "river_basins_lev05.json")))
    out = {}
    for name in ("Songhua", "Yellow River", "Hanjiang", "Minjiang", "Xijiang", "Huai"):
        g = unary_union([G[k] for k in spec[name]["units"] if k in G]).buffer(0)
        if name == "Huai":
            coast = json.load(open(os.path.join(S.DATA_A, "catchments", spec[name]["coast_geojson"])))["geometry"]
            g = unary_union([g, shape(coast)]).buffer(0).difference(box(120.4, 30.0, 123.5, 32.25))
        out[name] = g
    return out


def split_by_data(china, lon, lat):
    """Parts of China that hold cells of the gauge analysis (mainland, Hainan) and parts that hold none."""
    parts = list(getattr(china, "geoms", [china]))
    with_data, without = [], []
    for g in parts:
        x0, y0, x1, y1 = g.bounds
        sel = (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)
        hit = sel.any() and bool(shapely.contains_xy(g, lon[sel], lat[sel]).any())
        (with_data if hit else without).append(g)
    return unary_union(with_data), unary_union(without)


def clip_to(ax, artist, geom):
    path = shapely_to_path(ax.projection.project_geometry(geom, PC))
    patch = mpatches.PathPatch(path, transform=ax.transData, fc="none", ec="none")
    artist.set_clip_path(patch)


def precip_field():
    """Isohyet classes on a grid four times finer than the cells: the nearest-filled field is interpolated bilinearly
    between cell centres before it is classed, so class edges are smooth lines, not 0.25-degree steps."""
    z = np.load(os.path.join(S.DATA, "climate_cn05_1961_1998.npz"))
    g = np.load(os.path.join(HFM, "data", "cn05_national", "grid.npz"))
    c = np.load(os.path.join(HFM, "data", "cn05_national", "cells.npz"))
    F = np.full(g["mask"].shape, np.nan)
    F[c["row"], c["col"]] = z["p_ann"]
    idx = ndimage.distance_transform_edt(np.isnan(F), return_distances=False, return_indices=True)
    Fz = ndimage.zoom(F[tuple(idx)], 4, order=1)
    lat, lon = g["lat"].astype(float), g["lon"].astype(float)
    dy = (lat[0] - lat[-1]) / (Fz.shape[0] - 1)
    dx = (lon[-1] - lon[0]) / (Fz.shape[1] - 1)
    ext = [lon[0] - dx / 2, lon[-1] + dx / 2, lat[-1] - dy / 2, lat[0] + dy / 2]
    return z, ext, np.digitize(Fz, S.P_EDGES).astype(float)


def draw_climate(ax, ext, K, data_part, nodata_part, regrid=2200):
    im = ax.imshow(K, extent=ext, origin="upper", transform=PC, cmap=S.p_cmap(), vmin=-0.5, vmax=4.5,
                   interpolation="nearest", regrid_shape=regrid, zorder=1)
    clip_to(ax, im, data_part)
    ax.add_geometries([nodata_part], PC, facecolor=NODATA, edgecolor="none", zorder=1)
    return im


def main():
    S.setup()
    WMM, HMM = S.COL2 / S.MM, 89.0
    fig = plt.figure(figsize=(S.COL2, HMM * S.MM))
    fx = lambda mm: mm / WMM            # noqa: E731
    fy = lambda mm: mm / HMM            # noqa: E731
    z, ext, K = precip_field()
    china, others = countries()
    data_part, nodata_part = split_by_data(china, z["lon"], z["lat"])
    dashes = dash_line()
    basins = river_basins()
    b = np.load(os.path.join(HFM, "data", "runoff_hanjiang", "basins_hydrosheds.npz"))

    # ---------------------------------------------------------------- a: climate of China, grids, basins, gauges
    ax = fig.add_axes([fx(9.4), fy(12.0), fx(88.5), fy(71.0)], projection=ALB)
    ax.set_extent([73.0, 135.5, 16.0, 54.2], crs=PC)
    ax.set_anchor("NW")
    ax.apply_aspect()
    bb = ax.get_position()
    ax.set_facecolor(N.SEA)
    ax.add_geometries(others, PC, facecolor="#F5F5F3", edgecolor="#A6A6A6", linewidth=0.3, zorder=0.5)
    draw_climate(ax, ext, K, data_part, nodata_part)
    ax.add_geometries([china], PC, facecolor="none", edgecolor="#2E2E2E", linewidth=0.65, zorder=4)
    ax.add_geometries(dashes, PC, facecolor="none", edgecolor="#2E2E2E", linewidth=0.8, zorder=4)
    gl = ax.gridlines(crs=PC, draw_labels=True, x_inline=False, y_inline=False, linewidth=0.25, color="#FFFFFF",
                      alpha=0.7, xlocs=[80, 90, 100, 110, 120, 130], ylocs=[20, 30, 40, 50], zorder=2)
    gl.top_labels = gl.right_labels = False
    gl.rotate_labels = False
    gl.xpadding = gl.ypadding = 2
    gl.xlabel_style = gl.ylabel_style = {"size": N.SMALL, "color": N.INK}
    for name, g in basins.items():                                       # river basins of the grids, outlined
        ax.add_geometries([g], PC, facecolor="none", edgecolor=BASIN_EDGE, linewidth=0.5, zorder=5,
                          path_effects=[pe.Stroke(linewidth=1.2, foreground="white", alpha=0.75), pe.Normal()])
    ax.contour(b["lon"], b["lat"], b["mask_danjiangkou"].astype(float), levels=[0.5], colors=[BASIN_EDGE],
               linewidths=0.5, linestyles=[(0, (2.0, 1.0))], transform=PC, zorder=5)
    for k, (lt, ln) in REGIONS.items():
        xs, ys = rect_xy(lt, ln)
        ax.plot(xs, ys, color="white", lw=1.8, transform=PC, zorder=6, solid_joinstyle="miter")
        ax.plot(xs, ys, color=N.INK, lw=0.75, transform=PC, zorder=7, ls="-" if k != "huaiup" else (0, (2.4, 1.2)),
                solid_joinstyle="miter")
    for k, (tx, ty, ha, lead, name) in LABELS.items():
        ax.text(tx, ty, name, transform=PC, ha=ha, va="center", fontsize=N.TEXT, path_effects=N.halo(1.8), zorder=9,
                linespacing=1.0)
        if lead is not None:
            ax.plot([tx + (-0.35 if ha == "left" else 0.35), lead[0]], [ty, lead[1]], color=N.INK, lw=0.4, transform=PC,
                    zorder=8)
    for la_, lo_ in GAUGES.values():
        ax.plot(lo_, la_, marker="^", ms=3.4, mfc=N.INK, mec="white", mew=0.45, transform=PC, zorder=10)
    N.scale_bar(ax, 1000, 0.04, 0.235, segments=1)
    cax = fig.add_axes([bb.x0 + fx(3.5), bb.y0 + fy(4.2), fx(33.0), fy(1.6)])   # the isohyet classes
    from matplotlib.colors import BoundaryNorm
    bounds = [0] + S.P_EDGES + [2700]
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=S.p_cmap(), norm=BoundaryNorm(bounds, 5)), cax=cax,
                      orientation="horizontal", spacing="uniform", ticks=S.P_EDGES)
    cb.ax.set_xticklabels([str(v) for v in S.P_EDGES])
    cb.ax.tick_params(labelsize=N.SMALL, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.ax.set_title("Mean annual precipitation (mm)", fontsize=N.SMALL, pad=2.0, path_effects=N.halo(1.6))
    for t_ in cb.ax.get_xticklabels():                   # the key lies over the neighbouring countries, never over China
        t_.set_path_effects(N.halo(1.6))
    ax.spines["geo"].set_linewidth(0.6)
    iw, ih = 15.0, 20.5                                                  # South China Sea islands inset
    ins = fig.add_axes([bb.x1 - fx(iw + 0.6), bb.y0 + fy(0.6), fx(iw), fy(ih)], projection=PC)
    ins.set_extent([105.5, 122.5, 2.5, 24.5], crs=PC)
    ins.set_facecolor(N.SEA)
    ins.add_geometries(others, PC, facecolor="#F5F5F3", edgecolor="#A6A6A6", linewidth=0.25, zorder=0.5)
    draw_climate(ins, ext, K, data_part, nodata_part, regrid=900)
    ins.add_geometries([china], PC, facecolor="none", edgecolor="#2E2E2E", linewidth=0.45, zorder=2)
    ins.add_geometries(dashes, PC, facecolor="none", edgecolor="#2E2E2E", linewidth=0.8, zorder=3)
    ins.spines["geo"].set_linewidth(0.6)
    ins.text(0.5, 0.03, "South\nChina Sea", transform=ins.transAxes, ha="center", va="bottom", fontsize=N.SMALL,
             path_effects=N.halo(1.2), zorder=5, linespacing=0.95)

    # ---------------------------------------------------------------- b: climate space
    bx0, bw, bh = bb.x1 + fx(10.6), 1.0 - fx(0.5) - (bb.x1 + fx(10.6)), fy(40.0)
    axb = fig.add_axes([bx0, bb.y1 - bh, bw, bh])
    p, t = z["p_ann"], z["t_ann"]
    edges = [55] + S.P_EDGES + [2700]
    for k, col in enumerate(S.p_colors()):                               # the isohyet classes of a, as bands
        axb.axvspan(edges[k], edges[k + 1], color=col, lw=0, zorder=0)
    axb.scatter(p, t, s=0.22, c="#4D4D4D", alpha=0.35, lw=0, rasterized=True, zorder=1)
    lab = {"songhua": (540, -0.3, "Songhua", "center", "top", None),
           "loess": (372, 8.4, "Loess Plateau", "right", "center", None),
           "hanjiang": (735, 11.2, "Hanjiang", "right", "center", None),
           "djk": (905, 7.9, "Danjiangkou basin", "center", "top", None),
           "huaihe": (722, 14.7, "Huaihe", "right", "center", None),
           "huaiup": (690, 18.4, "Upper Huaihe", "right", "center", (905, 15.55)),
           "minjiang": (1310, 13.2, "Minjiang", "left", "center", None),
           "xijiang": (1540, 22.3, "Xijiang", "center", "bottom", None)}
    for g in S.GRIDS:
        m = z[f"grid_{g}"]
        ex, ey = S.ellipse_xy(np.log10(p[m]), t[m], n_std=1.0)
        axb.fill(10 ** ex, ey, color="white", alpha=0.45, lw=0, zorder=3)
        axb.plot(10 ** ex, ey, color=N.INK, lw=0.8, ls=(0, (2.2, 1.1)) if g == "djk" else "-", zorder=4)
        x_, y_, s_, ha_, va_, lead = lab[g]
        axb.text(x_, y_, s_, ha=ha_, va=va_, fontsize=N.SMALL, path_effects=N.halo(1.4), zorder=6, linespacing=1.0)
        if lead is not None:
            axb.plot([x_ * 1.03, lead[0]], [y_ - 0.4, lead[1]], color=N.INK, lw=0.4, zorder=5)
    axb.set_xscale("log")
    axb.set_xlim(55, 2700)
    axb.set_xticks([100, 200, 400, 800, 1600])
    axb.set_xticklabels(["100", "200", "400", "800", "1600"])
    axb.xaxis.set_minor_locator(plt.NullLocator())
    axb.set_ylim(-11, 27)
    axb.set_yticks([-10, 0, 10, 20])
    axb.set_xlabel("Mean annual precipitation (mm)", labelpad=1.5)
    axb.set_ylabel("Mean temperature (°C)", labelpad=1.5)

    # key under panel b: one grid of glyphs
    hs = [mpatches.Patch(fc="none", ec=N.INK, lw=0.75, label="Grid (12 × 24 cells)"),
          mpatches.Patch(fc="none", ec=BASIN_EDGE, lw=0.5, label="River basin"),
          mpatches.Patch(fc="none", ec=BASIN_EDGE, lw=0.5, ls=(0, (2.0, 1.0)), label="Danjiangkou basin"),
          plt.Line2D([], [], marker="^", ms=3.6, mfc=N.INK, mec="white", mew=0.5, ls="", label="River gauge"),
          mpatches.Patch(fc=NODATA, ec="none", label="No gauge analysis"),
          plt.Line2D([], [], color="#2E2E2E", lw=0.65, label="National boundary"),
          plt.Line2D([], [], color=N.INK, lw=0.75, label="Grid, 1-SD ellipse"),
          plt.Line2D([], [], ls="", marker="o", ms=1.6, mfc="#4D4D4D", mec="none", alpha=0.6, label="Cell of China")]
    lg = fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(bx0 - fx(10.0), bb.y1 - bh - fy(8.2)), ncol=2,
                    frameon=False, fontsize=N.SMALL, handlelength=1.4, columnspacing=1.0, labelspacing=0.3, borderpad=0.1)
    S.subcap_row(fig, [([ax], "a", "Mean annual precipitation, grids, and gauges"),
                       ([axb, lg], "b", "Climates of the grids")])
    S.save(fig, "fig_study_area")


if __name__ == "__main__":
    main()
