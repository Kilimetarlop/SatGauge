"""Paper B core result (validation, R15 gauge-density experiments), drawn as tile matrices in paper B's grammar (author
review 2026-11-21: "两个论文的图太相似了，你做出差异化，而且我很讨厌哑铃图"; paper A draws its results as lines by lead).
Rows: the eight grids, shared by all panels.
(a, b) Error increase of the forecast without satellites when the recent gauge observations come from a sparser network,
       relative to the full network, for precipitation, temperature, and wind speed, at day 1 and over days 1-15
       (percent, printed in each tile).
(c, d) Change of the error when satellite soil moisture and precipitation (aligned, lag 1) are added, and change when
       the forecast without satellites is retrained with new seeds, at each density, over days 1-15 and at day 1
       (x 1e-3; navy = lower error). Tiles beyond the training-noise threshold (theta = 2.6e-3, three-seed ensembles,
       fixed beforehand) or the first-day noise band (2 x 4.0e-3) are outlined in red."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import style_b as S  # noqa: E402
import nature_style as N  # noqa: E402

R15 = os.path.join(S.ROOT, "exp_record", "r15")
SAT = os.path.join(S.ROOT, "exp_record", "sat")
GRIDS = S.GRIDS
LEVELS = [("G0", "Full"), ("G1s2", "1/4"), ("G1s4", "1/16"), ("G1s8", "1/64"), ("G2", "None")]
FILES = {"G1s2": ("G1s2_{}.json", "g1s2"), "G1s4": ("G1s4_{}.json", "g1s4"), "G1s8": ("G1s8_{}.json", "g1s8"),
         "G2": ("EB3_{}.json", "g2")}
THETA, SIG1 = 2.6, 4.03
WMM, HMM = S.COL2 / S.MM, 55.6
TW, TH, GG = 3.4, 3.3, 0.8                           # tile width, tile height, gap between groups (mm)
TOP = 8.0                                            # top of the tiles (mm from the top edge): key, head, verdict


def msss(g, lv):
    if lv == "G0":
        f = os.path.join(R15, "DENSE_djk.json") if g == "djk" else os.path.join(SAT, f"DENSE_sat1_{g}.json")
        return json.load(open(f))["results"]["simple_terrain.npz"]["msss"]
    f, pre = FILES[lv]
    return json.load(open(os.path.join(R15, f.format(g))))["results"][f"r15/{pre}_nosat.npz"]["msss"]


def axmm(fig, x, top, w, h):
    return fig.add_axes([x / WMM, (HMM - top - h) / HMM, w / WMM, h / HMM])


def tiles(fig, x, M, cmap, norm, labels, head, fmt=None, out=None, dots=None, verdict=None):
    """One block of tiles: rows = grids, columns = networks; values printed with `fmt`; `out` outlines tiles; `dots`
    marks tiles that a start bootstrap alone separates from zero; `verdict` is the second head line, the point of the
    block at a glance (author review 2026-11-23): a text, or counts of outlined and dotted tiles."""
    nr, nc = M.shape
    ax = axmm(fig, x, TOP, nc * TW, nr * TH)
    ax.imshow(M, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest", extent=[-0.5, nc - 0.5, nr - 0.5, -0.5])
    for i in range(1, nr):
        ax.axhline(i - 0.5, color="white", lw=0.3)
    for j in range(1, nc):
        ax.axvline(j - 0.5, color="white", lw=0.3)
    if fmt is not None:
        for i in range(nr):
            for j in range(nc):
                v = M[i, j]
                rgb = np.array(cmap(norm(v))[:3])
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=N.SMALL,
                        color="white" if rgb @ [0.299, 0.587, 0.114] < 0.5 else N.INK)
    if out is not None:
        for i, j in zip(*np.where(out)):
            ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec=S.C["mark"], lw=0.8, zorder=5))
    if dots is not None:
        for i, j in zip(*np.where(dots)):
            rgb = np.array(cmap(norm(M[i, j]))[:3])
            col = "white" if rgb @ [0.299, 0.587, 0.114] < 0.5 else N.INK
            ax.plot(j, i, "o", ms=1.7, mfc=col, mec=col, mew=0, zorder=6)
    ax.set_xticks(range(nc))
    ax.set_xticklabels(labels, rotation=90, fontsize=N.SMALL)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text((nc - 1) / 2, -1.45, head, ha="center", va="bottom", fontsize=N.SMALL)
    if isinstance(verdict, str):
        ax.text((nc - 1) / 2, -0.62, verdict, ha="center", va="bottom", fontsize=N.SMALL, fontweight="bold")
    elif verdict is not None:                                # counts: outlined tiles, dotted tiles
        n_out, n_dot = verdict
        y = -0.92
        ax.plot((nc - 1) / 2 - 1.55, y, "s", ms=3.0, mfc="none", mec=S.C["mark"], mew=0.8, clip_on=False)
        ax.text((nc - 1) / 2 - 1.2, y, f"{n_out}", ha="left", va="center", fontsize=N.SMALL, fontweight="bold")
        ax.plot((nc - 1) / 2 + 0.25, y, "o", ms=1.9, mfc=N.INK, mec=N.INK, mew=0, clip_on=False)
        ax.text((nc - 1) / 2 + 0.55, y, f"{n_dot}", ha="left", va="center", fontsize=N.SMALL)
    return ax


def cbar(fig, x, w, top, cmap, norm, ticks, labels, title, band=None, band_label=None):
    cax = axmm(fig, x, top, w, 1.3)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, orientation="horizontal", ticks=ticks)
    cb.ax.set_xticklabels(labels)
    cb.ax.tick_params(labelsize=N.SMALL, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.set_label(title, fontsize=N.SMALL, labelpad=1.0)
    if band is not None:                                    # the noise band as a bracket above the bar
        lo, hi = band
        cax.plot([lo, lo, hi, hi], [1.35, 1.9, 1.9, 1.35], color=N.INK, lw=0.45, clip_on=False,
                 transform=cax.get_xaxis_transform())
        if band_label:
            cax.text((lo + hi) / 2, 2.25, band_label, ha="center", va="bottom", fontsize=N.SMALL,
                 transform=cax.get_xaxis_transform())
    return cax


def main():
    S.setup()
    summ = json.load(open(os.path.join(R15, "gauge_density_summary.json")))
    fig = plt.figure(figsize=(S.COL2, HMM * S.MM))
    x0 = 17.6
    for i, g in enumerate(GRIDS):                         # row labels, shared by the four panels
        fig.text((x0 - 0.8) / WMM, (HMM - TOP - (i + 0.5) * TH) / HMM, ("Danjiangkou" if g == "djk" else S.NAMES[g]), ha="right",
                 va="center", fontsize=N.SMALL)
    seq, snorm = S.GAUGE_SEQ, Normalize(0, 50)
    pct = lambda v: (f"{v:.0f}" if abs(v) >= 0.5 else "0").replace("-", "−")      # noqa: E731
    xs = {}
    for p, grp in enumerate(["d1", "d1-15"]):              # (a, b) error increase by variable and network
        xb = x0 + p * (3 * 4 * TW + 2 * GG + 2.4)
        axs = []
        for v, head in enumerate(["Precip.", "Temp.", "Wind"]):
            M = np.array([[100 * ((1 - msss(g, lv)[grp][v]) / (1 - msss(g, "G0")[grp][v]) - 1) for lv, _ in LEVELS[1:]]
                          for g in GRIDS])
            axs.append(tiles(fig, xb + v * (4 * TW + GG), M, seq, snorm, [lab for _, lab in LEVELS[1:]], head, pct,
                             verdict=f"up to {max(int(np.round(M).max()), 0)}%"))
        xs["ab"[p]] = (xb, axs)
    xc0 = x0 + 2 * (3 * 4 * TW + 2 * GG) + 2.4 + 2.4
    for p, (grp, band) in enumerate([("d1-15", THETA), ("d1", 2 * SIG1)]):    # (c, d) satellite and seed changes
        xb = xc0 + p * (2 * 5 * TW + GG + 2.4)
        dnorm = TwoSlopeNorm(0, -2 * band, 2 * band)
        axs = []
        for k, (key, head) in enumerate([("sat", "Satellites added"), ("rep", "New seeds")]):
            M = np.array([[1e3 * summ[g][lv][key][grp]["diff"] for lv, _ in LEVELS] for g in GRIDS])
            ci = np.array([[summ[g][lv][key][grp]["ci95"] for lv, _ in LEVELS] for g in GRIDS])
            boot = (ci[..., 0] > 0) | (ci[..., 1] < 0)        # a start bootstrap alone calls these significant
            out = np.abs(M) > band
            axs.append(tiles(fig, xb + k * (5 * TW + GG), M, S.DIV, dnorm, [lab for _, lab in LEVELS], head,
                             out=out, dots=boot, verdict=(int(out.sum()), int(boot.sum()))))
        xs["cd"[p]] = (xb, axs, band, dnorm)
    ytb = TOP + 8 * TH + 8.2                              # colour bars under the tiles
    xa = xs["a"][0]
    wab = 2 * (3 * 4 * TW + 2 * GG) + 2.4
    ca = cbar(fig, xa + 2.0, 0.5 * wab, ytb, seq, snorm, [0, 10, 20, 30, 40, 50],
              ["0", "10", "20", "30", "40", "≥50"], "MSE increase over the full network (%)")
    cc = cbar(fig, xs["c"][0] + 3.0, 2 * 5 * TW + GG - 6.0, ytb, S.DIV, xs["c"][3], [-5, -2.6, 0, 2.6, 5],
              ["−5", "−2.6", "0", "2.6", "5"], r"$\Delta$MSE ($\times10^{-3}$), bracket $\pm\theta$", (-2.6, 2.6), None)
    cd = cbar(fig, xs["d"][0] + 3.0, 2 * 5 * TW + GG - 6.0, ytb, S.DIV, xs["d"][3], [-16, -8.1, 0, 8.1, 16],
              ["−16", "−8.1", "0", "8.1", "16"], r"$\Delta$MSE ($\times10^{-3}$), bracket $\pm2\sigma_1$", (-8.1, 8.1), None)
    wa, wc = 3 * 4 * TW + 2 * GG, 2 * 5 * TW + GG
    cl, cr = x0 - 1.0, xs["d"][0] + wc + 1.0              # captions at fixed places, centred on their tiles; the
    cap = fig.add_axes([cl / WMM, 0, (cr - cl) / WMM, 1])  # caption layer spans the tiles only, not the page width
    cap.set_xlim(cl, cr)
    cap.set_ylim(HMM, 0)
    cap.axis("off")
    kx, ky = xa + 0.5 * wab + 7.0, ytb + 1.2               # key of the marks of (c, d), beside the bar of (a, b)
    cap.plot(kx, ky, "s", ms=3.0, mfc="none", mec=S.C["mark"], mew=0.8)
    cap.text(kx + 1.2, ky, "beyond the noise band", ha="left", va="center", fontsize=N.SMALL)
    cap.plot(kx, ky + 3.4, "o", ms=1.9, mfc=N.INK, mec=N.INK, mew=0)
    cap.text(kx + 1.2, ky + 3.4, r"start bootstrap alone, $p<0.05$", ha="left", va="center", fontsize=N.SMALL)
    cap.text(x0 - 0.8, TOP + 8 * TH + 4.0, "Network", ha="right", va="center", fontsize=N.SMALL)   # row of the tick labels
    yc = ytb + 9.4
    for key, w, title in (("a", wa, "Error increase, day 1"), ("b", wa, "Error increase, days 1–15"),
                          ("c", wc, "Satellite change, days 1–15"), ("d", wc, "Satellite change, day 1")):
        S.subcap_text(cap, xs[key][0] + w / 2, yc, key, title)
    S.save(fig, "fig_density")


if __name__ == "__main__":
    main()
