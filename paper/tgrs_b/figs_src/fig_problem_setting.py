"""Paper B problem setting, Nature standard (Hydro Skills).

a  Recent gauge observations at five network densities: the gauge wind of day t0-1 on the corrected Danjiangkou grid as
   the full network gives it, as networks keeping one cell in 4, 16, or 64 give it after inverse-distance filling (dots:
   the kept cells), and without recent gauge data (figs_data/b_setting_sample.npz, prep_setting_sample.py).
b  The clocks of the modalities around the issue time: a satellite product closed on a UTC day reaches 12 h into the
   first target day unless it is lagged by one day.
c  The satellite fields that enter at the lag of one day: soil moisture and precipitation of UTC day t0-2."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import style_b as S  # noqa: E402  paper B's colours (gauge brown, satellite navy)
import nature_style as N  # noqa: E402

OUT = os.path.join(HERE, "..", "figs")
DATA = os.path.join(HERE, "..", "figs_data")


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
    c = (lon >= view[0] - 0.8) & (lon <= view[1] + 0.8)        # wide enough to hold the whole basin
    r = (lat >= view[2] - 0.8) & (lat <= view[3] + 0.8)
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


def field(ax, z, a, cmap, vmin, vmax, dots=None, hatch=False):
    lat, lon, m = z["lat"], z["lon"], z["mask"].astype(bool)
    ext = [lon[0] - 0.125, lon[-1] + 0.125, lat[-1] - 0.125, lat[0] + 0.125]
    rows, cols = np.where(m.any(1))[0], np.where(m.any(0))[0]
    view = [lon[cols[0]] - 0.2, lon[cols[-1]] + 0.2, lat[rows[-1]] - 0.2, lat[rows[0]] + 0.2]
    if hatch:
        ax.imshow(np.where(m, 1.0, np.nan), extent=ext, origin="upper", cmap="Greys", vmin=0, vmax=8,
                  interpolation="nearest")
    else:
        ax.imshow(a, extent=ext, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    # the basin at 15": the cells are clipped to it and it is outlined, instead of the 0.25-degree cell edges
    lo15, la15, m15 = djk_basin_15s(ax, view, cells=m)
    ax.contour(lo15, la15, m15, levels=[0.5], colors=[N.INK], linewidths=0.6, zorder=4)
    rr, cc = np.where(m15 > 0.5)                                 # the view holds the whole basin, not only its cells
    view = [min(view[0], lo15[cc].min() - 0.06), max(view[1], lo15[cc].max() + 0.06),
            min(view[2], la15[rr].min() - 0.06), max(view[3], la15[rr].max() + 0.06)]
    if dots is not None:
        gi, gj = np.where(dots)
        ax.plot(lon[gj], lat[gi], "o", ms=1.9, mfc=N.INK, mec="white", mew=0.3, ls="none")
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    ax.set_aspect(1.0 / np.cos(np.radians(np.mean(view[2:]))))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def main():
    S.setup()
    z = np.load(os.path.join(DATA, "b_setting_sample.npz"))
    WMM, HMM = S.COL2 / S.MM, 76.0
    fig = plt.figure(figsize=(S.COL2, HMM * S.MM))
    fx = lambda mm: mm / WMM            # noqa: E731
    fy = lambda mm: mm / HMM            # noqa: E731
    wcm = S.GAUGE_SEQ
    vmin, vmax = 0.4, float(np.nanpercentile(z["wind"], 99))

    # ---------------------------------------------------------------- a: five gauge densities
    panels = [("Full network", z["wind"], None, False), ("1 cell in 4", z["wind_s2"], z["gauge_s2"], False),
              ("1 cell in 16", z["wind_s4"], z["gauge_s4"], False), ("1 cell in 64", z["wind_s8"], z["gauge_s8"], False),
              ("No recent gauges: climatology", None, None, True)]
    x0, gap, mw, mh, ytop = 2.0, 3.0, 31.0, 17.5, HMM - 9.5
    a_axes = []
    for i, (ttl, a, dots, hatch) in enumerate(panels):
        ax = fig.add_axes([fx(x0 + i * (mw + gap)), fy(ytop - mh), fx(mw), fy(mh)])
        a_axes.append(ax)
        field(ax, z, a, wcm, vmin, vmax, dots, hatch)
        ax.set_title(ttl, fontsize=N.SMALL, pad=1.5, loc="left")
    cax = fig.add_axes([fx(x0 + 3 * (mw + gap) + mw * 0.35), fy(ytop - mh - 3.4), fx(mw * 0.62), fy(1.3)])
    a_axes.append(cax)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=wcm, norm=plt.Normalize(vmin, vmax)), cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=N.SMALL, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    fig.text(fx(x0 + 3 * (mw + gap) + mw * 0.33), fy(ytop - mh - 2.75), r"Gauge wind, day $t_0{-}1$ (m s$^{-1}$)",
             fontsize=N.SMALL, ha="right", va="center")
    S.subcap_row(fig, [(a_axes, "a", f"Recent gauge observations at five network densities, Danjiangkou grid, start "
                                     f"{str(z['start'])}")])

    # ---------------------------------------------------------------- b: clocks
    ylow = ytop - mh - 8.5
    cx = fig.add_axes([fx(37), fy(8.5), fx(66), fy(ylow - 13.5)])
    rows = [("Target day $t_0$ (lead 1)", 12, 36, "white", N.INK),
            ("Gauge day $t_0{-}1$", -12, 12, S.C["gauge"], S.C["gauge"]),
            ("Satellite UTC day $t_0{-}1$", 0, 24, S.C["satellite"], S.C["satellite"]),
            ("Satellite UTC day $t_0{-}2$", -24, 0, S.C["satellite"], S.C["satellite"])]
    for i, (lab, a_, b_, fc, ec) in enumerate(rows):
        cx.add_patch(mpatches.Rectangle((a_, -i - 0.3), b_ - a_, 0.6, fc=fc, ec=ec if fc == "white" else S.dark(fc), lw=0.6))
        cx.text(-25.2, -i, lab, ha="right", va="center", fontsize=N.SMALL)
    cx.add_patch(mpatches.Rectangle((12, -2 - 0.3), 12, 0.6, fill=False, ec=S.C["mark"], lw=0.8, hatch="////"))
    cx.plot(18, -1.5, marker="^", ms=7.6, mfc="white", mec=S.C["mark"], mew=0.8, zorder=6)
    cx.text(18, -1.47, "!", ha="center", va="center", fontsize=5.8, color=S.C["mark"], zorder=7, fontweight="bold")
    cx.text(24.8, -2.0, "12 h inside\nthe target day", ha="left", va="center", fontsize=N.SMALL, linespacing=1.0)
    cx.text(0.8, -3.0, "lag 1: used", ha="left", va="center", fontsize=N.SMALL)
    cx.plot(0, -4, marker="D", ms=3.4, mfc=S.C["reanalysis"], mec=S.dark(S.C["reanalysis"]), mew=0.4)
    cx.text(-25.2, -4, "Reanalysis analysis", ha="right", va="center", fontsize=N.SMALL)
    cx.add_patch(mpatches.Rectangle((0, -5 - 0.3), 36.9, 0.6, fc=S.LIGHT["nwp"], ec=S.C["nwp"], lw=0.6))  # run, open-ended
    cx.text(-25.2, -5, "Forecast-model run", ha="right", va="center", fontsize=N.SMALL)
    cx.axvline(12, color=N.INK, lw=0.7, ls=(0, (3, 1.5)))
    cx.text(12.6, 0.55, r"issue time $\tau(t_0)$", ha="left", va="bottom", fontsize=N.SMALL)
    cx.set_xlim(-25, 37)
    cx.set_ylim(-5.55, 0.95)
    cx.set_yticks([])
    cx.set_xticks([-24, -12, 0, 12, 24, 36])
    cx.set_xticklabels(["00\n$t_0{-}2$", "12", "00\n$t_0{-}1$", "12", "00\n$t_0$", "12"], linespacing=1.0)
    cx.spines["left"].set_visible(False)
    cx.set_xlabel("UTC hour and day")

    # ---------------------------------------------------------------- c: satellite fields at lag 1
    scm = S.SAT_SEQ
    sm, pr = z["sat_sm"], np.sqrt(np.maximum(z["sat_pr"], 0))
    specs = [("Soil moisture", sm, float(np.nanpercentile(sm, 2)), float(np.nanpercentile(sm, 98)), r"m$^3$ m$^{-3}$"),
             ("Precipitation", pr, 0.0, float(np.nanpercentile(pr, 99)), r"mm$^{1/2}$")]
    c_axes = []
    for i, (ttl, a, lo, hi, unit) in enumerate(specs):
        x = 116 + i * 34.0
        ax = fig.add_axes([fx(x), fy(14.0), fx(31.0), fy(ylow - 21.0)])
        c_axes.append(ax)
        field(ax, z, a, scm, lo, hi)
        gi, gj = np.where(z["mask"].astype(bool) & np.isnan(a))
        if len(gi):                                   # the cell without a retrieval, labelled where it stands
            ax.annotate("No retrieval", xy=(z["lon"][gj[0]], z["lat"][gi[0]]), xytext=(0.01, 0.02),
                        textcoords="axes fraction", ha="left", va="bottom", fontsize=N.SMALL,
                        arrowprops=dict(arrowstyle="-", lw=0.45, color=N.INK, shrinkA=0.5, shrinkB=2.0))
        ax.set_title(ttl + r", UTC day $t_0{-}2$", fontsize=N.SMALL, pad=1.5, loc="left")
        cax = fig.add_axes([fx(x + 2.0), fy(9.0), fx(27.0), fy(1.3)])
        c_axes.append(cax)
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=scm, norm=plt.Normalize(lo, hi)), cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=N.SMALL, length=1.5, pad=1)
        cb.outline.set_linewidth(0.4)
        cb.set_label(unit, fontsize=N.SMALL, labelpad=1.0)
    S.subcap_row(fig, [([cx], "b", "Clocks around the issue time"),
                       (c_axes, "c", "Satellite fields that close before the issue time")])
    os.makedirs(OUT, exist_ok=True)
    N.save(fig, os.path.join(OUT, "fig_problem_setting"))


if __name__ == "__main__":
    main()
