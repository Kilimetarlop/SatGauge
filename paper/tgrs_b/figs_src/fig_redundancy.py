"""Why the satellite modalities add nothing, in paper B's colours (author review 2026-11-21: figures differ from
paper A, no dumbbell form): (a-d) per-cell correlation of the 30-day satellite soil-moisture anomaly with the 30-day
gauge precipitation anomaly (fit span), navy ramp of the satellites; (e-g) correlation of the aligned satellite
features with the observed anomaly at lead 1 and with the residual of the full-network forecast (bars: mean of the
eight grids; dots: the grids; no whiskers)."""
import os
import sys

HERE_B = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_B)

import json

import cartopy.io.shapereader as shpreader
import matplotlib.patheffects as pe
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from shapely.geometry import box, shape
from shapely.ops import linemerge, unary_union

import style_b as S
import nature_style as N

DATA = os.path.join(HERE_B, "..", "figs_data", "interp")
GRIDS = ["djk", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
NAMES = dict(S.GRID_NAMES, djk="Danjiangkou basin")
MAPS = ["djk", "huaihe", "loess", "songhua"]
FEAT = [("sm", 0, "SM 3 d"), ("sm", 1, "SM 30 d"), ("pr", 0, "Rain 1 d"), ("pr", 1, "Rain 3 d"), ("pr", 2, "Rain 7 d")]
SEQ = S.SAT_SEQ

TGRS = os.path.join(HERE_B, "..", "..", "tgrs", "figs_data")
HFM = os.path.abspath(os.path.join(S.ROOT, "..", "HydroFM"))
BASIN_OF = {"djk": "Danjiangkou", "huaihe": "Huai", "loess": "Yellow River", "songhua": "Songhua"}
DIVIDE, BASIN = "#4D4D4D", "#111111"                # dark lines over the navy ramp
HALO = [pe.Stroke(linewidth=1.05, foreground="white"), pe.Normal()]
HALO_B = [pe.Stroke(linewidth=1.9, foreground="white"), pe.Normal()]
_UNITS = {}


_DJK15 = {}
GAP = "#A8A8A8"                                     # grid cell without a satellite retrieval


def gap_layer(ax, im, gap):
    """Grey cells where the satellite product has no retrieval (open water, quality flags), over image `im`."""
    from matplotlib.colors import ListedColormap
    return ax.imshow(np.where(gap, 1.0, np.nan), extent=im.get_extent(), origin=im.origin, aspect=ax.get_aspect(),
                     cmap=ListedColormap([GAP]), vmin=0, vmax=2, interpolation="nearest", zorder=im.get_zorder())


def djk_basin_15s(ax, view, cells=None):
    """The Danjiangkou basin above the dam at 15" (HydroSHEDS): every image of `ax` is clipped to it, and its outline
    is returned for drawing. The mask is cut to the view first, so that contouring stays fast. NaN cells inside
    `cells` (the grid cells of the basin) have no retrieval: they stay grey, never filled."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    if not _DJK15:
        b = np.load(os.path.join(S.ROOT, "..", "HydroFM", "data", "runoff_hanjiang", "basins_hydrosheds.npz"))
        _DJK15.update(lon=b["lon"], lat=b["lat"], m=b["mask_danjiangkou"].astype(float))
    lon, lat, m = _DJK15["lon"], _DJK15["lat"], _DJK15["m"]
    c = (lon >= view[0] - 0.1) & (lon <= view[1] + 0.1)
    r = (lat >= view[2] - 0.1) & (lat <= view[3] + 0.1)
    lo, la, mm = lon[c], lat[r], m[np.ix_(r, c)]
    cf = ax.contourf(lo, la, mm, levels=[0.5, 1.5], colors="none")
    paths = cf.get_paths() if hasattr(cf, "get_paths") else [p for col in cf.collections for p in col.get_paths()]
    clip = PathPatch(Path.make_compound_path(*paths), transform=ax.transData, fc="none", ec="none")
    from scipy import ndimage
    for im in list(ax.images):
        data = np.ma.filled(np.ma.asarray(im.get_array(), dtype=float), np.nan)
        gap = np.isnan(data) & cells if cells is not None else np.zeros(data.shape, bool)  # no retrieval
        if np.isnan(data).any() and not np.isnan(data).all():  # basin slivers outside the grid cells take the
            idx = ndimage.distance_transform_edt(np.isnan(data), return_distances=False, return_indices=True)
            im.set_data(np.where(gap, np.nan, data[tuple(idx)]))  # nearest cell, then the basin clips them
        im.set_clip_path(clip)
        if gap.any():                                    # cells without a retrieval stay visible as gaps
            gap_layer(ax, im, gap).set_clip_path(clip)
    return lo, la, mm


def units_lev05():
    """HydroBASINS level-5 units (Lehner and Grill, 2013), the sub-basins drawn inside each grid."""
    if not _UNITS:
        d = os.path.join(TGRS, "hydrobasins", "hybas_as_lev05_v1c")
        rd = shpreader.Reader(os.path.join(d, [f for f in os.listdir(d) if f.endswith(".shp")][0]))
        _UNITS.update({int(r.attributes["HYBAS_ID"]): r.geometry for r in rd.records()})
    return _UNITS


def river_basin(name):
    """The river basin of a grid, as on the study-area map (figs_data/catchments/river_basins_lev05.json)."""
    U = units_lev05()
    spec = json.load(open(os.path.join(TGRS, "catchments", "river_basins_lev05.json")))
    g = unary_union([U[k] for k in spec[name]["units"] if k in U]).buffer(0)
    if name != "Huai":
        return g
    coast = json.load(open(os.path.join(TGRS, "catchments", spec[name]["coast_geojson"])))["geometry"]  # Lianyungang-Rizhao
    return unary_union([g, shape(coast)]).buffer(0).difference(box(120.4, 30.0, 123.5, 32.25))


def draw_lines(ax, geom, **kw):
    """Draw a (multi)line as few long paths, so that a halo does not cover the core where short pieces meet."""
    if geom.geom_type == "MultiLineString":
        geom = linemerge(geom)
    elif geom.geom_type == "GeometryCollection":
        geom = linemerge([g for g in geom.geoms if g.geom_type in ("LineString", "MultiLineString")])
    geom = geom.simplify(0.006)
    for part in getattr(geom, "geoms", [geom]):
        if part.is_empty:
            continue
        if part.geom_type == "MultiLineString":
            for q in part.geoms:
                ax.plot(*q.xy, **kw)
        elif part.geom_type in ("LineString", "LinearRing"):
            ax.plot(*part.xy, **kw)


def basin_overlay(ax, g, ext, cells):
    """Sub-basin divides (thin) and the river-basin boundary (thick) inside the frame of one grid map."""
    frame = box(ext[0], ext[2], ext[1], ext[3])
    U = units_lev05()
    divides = unary_union([u.boundary for u in U.values() if u.intersects(frame)]).intersection(frame)
    draw_lines(ax, divides, color=DIVIDE, lw=0.55, zorder=4, path_effects=HALO, solid_capstyle="round")
    if BASIN_OF[g] == "Danjiangkou":                  # the basin above the dam, from 15" HydroSHEDS
        lo, la, mm = djk_basin_15s(ax, ext, cells)   # cells clipped to the basin, not cut at cell edges
        cs = ax.contour(lo, la, mm, levels=[0.5], colors=[BASIN], linewidths=1.0, zorder=5)
        for c in cs.collections if hasattr(cs, "collections") else [cs]:
            c.set_path_effects(HALO_B)
    else:
        im = ax.images[0]
        gap = np.isnan(np.ma.filled(np.ma.asarray(im.get_array(), dtype=float), np.nan)) & cells
        if gap.any():                                # Hongze Lake: no soil-moisture retrieval over open water
            gap_layer(ax, im, gap)
        draw_lines(ax, river_basin(BASIN_OF[g]).boundary.intersection(frame), color=BASIN, lw=1.0, zorder=5,
                   path_effects=HALO_B)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])



def main():
    S.setup()
    fig = plt.figure(figsize=(S.COL2, 3.15))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.15], hspace=0.3)
    top = gs[0].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.08)
    for i, g in enumerate(MAPS):
        a = np.load(os.path.join(DATA, f"A_{g}.npz"))
        m = a["mask"].astype(bool)
        img = np.full(m.shape, np.nan)
        img[m] = a["sm30_vs_p30_corr"]
        ax = fig.add_subplot(top[0, i])
        lat, lon = a["lat"], a["lon"]
        im = ax.imshow(img, cmap=SEQ, vmin=0, vmax=0.8, extent=[lon.min() - 0.125, lon.max() + 0.125, lat.min() - 0.125,
                                                                    lat.max() + 0.125], origin="upper", interpolation="nearest",
                       aspect=1.0 / np.cos(np.radians(float(np.mean(lat)))))
        basin_overlay(ax, g, [lon.min() - 0.125, lon.max() + 0.125, lat.min() - 0.125, lat.max() + 0.125], m)
        ax.set_anchor("N")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.5)
        ax.set_title(f"({'abcd'[i]}) {NAMES[g]}", loc="left", fontsize=7.6)
        ax.text(1.0, 1.025, f"mean {np.nanmean(img):.2f}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.5)                            # above the frame: the label hides no cell or divide
    keys = [plt.Line2D([], [], color=DIVIDE, lw=0.55, label="Sub-basin divide, HydroBASINS level 5"),
            plt.Line2D([], [], color=BASIN, lw=1.0, label="River basin boundary"),
            mpatches.Patch(fc=GAP, ec="none", label="No soil-moisture retrieval")]
    fig.legend(handles=keys, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.985), fontsize=N.SMALL,
               handlelength=2.0, columnspacing=1.6, borderaxespad=0.0)
    cax = fig.add_subplot(top[0, 4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Correlation,\n30-d moisture vs rain", fontsize=N.SMALL, linespacing=1.25)
    cb.ax.tick_params(labelsize=6.3, length=1.5)
    cb.outline.set_linewidth(0.4)
    bot = gs[1].subgridspec(1, 3, wspace=0.3)
    D = {g: np.load(os.path.join(DATA, f"D_{g}.npz")) for g in GRIDS}
    x = np.arange(len(FEAT))
    for v in range(3):                                    # each variable on its own scale, so every panel is filled
        ax = fig.add_subplot(bot[0, v])
        rng = np.random.default_rng(7 + v)
        top = 0.0
        means = {}
        for k, (key, col, off, lab) in enumerate([("obs", "#C9D6EA", -0.2, "with observed anomaly"),
                                                  ("residual", S.C["satellite"], 0.2, "with forecast residual")]):
            vals = np.array([[abs(D[g][f"sat_{src}_corr_{key}"][fi, 0, v]) for src, fi, _ in FEAT] for g in GRIDS])
            top = max(top, vals.max())
            m = vals.mean(0)
            means[key] = vals.mean()
            ax.bar(x + off, m, width=0.38, color=col, ec=S.dark(col, 0.7), lw=0.4, label=lab, zorder=2)
            for j in range(len(FEAT)):                        # the eight grids as dots on their bar
                ax.plot(x[j] + off + rng.uniform(-0.1, 0.1, len(GRIDS)), vals[:, j], "o", ms=2.1, mfc="white",
                        mec=N.INK, mew=0.4, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([f[2].replace(" ", "\n", 1) for f in FEAT], fontsize=N.SMALL, linespacing=1.0)
        ax.set_xlabel("Satellite input", labelpad=1)
        ax.set_ylim(0, 1.36 * top)                            # headroom for the point of the panel
        ax.text(0.02, 0.95, f"the forecast residual keeps {100 * means['residual'] / means['obs']:.0f}%",
                transform=ax.transAxes, ha="left", va="center", fontsize=6.6, fontweight="bold", color=N.INK)
        ax.set_title(f"({'efg'[v]}) {S.VARS[v]}, lead 1", loc="left", fontsize=7.6)
        ax.set_ylabel("|Correlation|", labelpad=1)
        if v == 2:                                            # below the line that states the point of the panel
            ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.89), fontsize=6.4, handlelength=1.2, borderaxespad=0.0,
                      ncol=1)
    fig.subplots_adjust(left=0.07, right=0.952, top=0.93, bottom=0.16)
    N.save(fig, os.path.join(HERE_B, "..", "figs", "fig_redundancy"))


if __name__ == "__main__":
    main()
