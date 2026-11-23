"""Paper B: how far ahead and where real-time gauges matter, and what the satellites add beyond two weeks and to
streamflow (validation; author review 2026-11-23: "目前B的结果展示不够丰富，需要你进一步完善结果展示"). Paper B's grammar:
tile matrices with printed values, B's colours, dots for what a start bootstrap alone calls significant (as in Fig. 4).
(a) MSE increase of the forecast without satellites over the full network, by lead group and gauge network, median of
    the eight grids (R15 G1, EB3); bold head: no gauges, day 1 -> days 8-15.
(b) The no-gauge loss of first-day temperature and of wind over days 1-15 against the relief of each grid: the mean
    within-cell standard deviation of ETOPO1 elevation (2 arc-min) over the valid cells; Spearman correlations. An
    exploratory association over eight grids, reported as such in the text.
(c) Subseasonal satellite terms (soil moisture, OLR, both) against the trend control, per grid, days 16-30 and 31-64
    (R12, ridge terms); dots: significantly lower error (start bootstrap, p < 0.05); the criterion fixed before the run.
(d) Streamflow: NSE change against the base run at the four gauges for satellites in the forcing and the streamflow
    network, soil moisture in the streamflow network only, and new seeds; dots: flow MSE significantly lower than the
    base run's (paired block bootstrap, p < 0.05).
Every printed number is computed here from the result files. Downloaded data (ETOPO): run with python -I."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402
from scipy.io import netcdf_file  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import style_b as S  # noqa: E402
import nature_style as N  # noqa: E402

R15 = os.path.join(S.ROOT, "exp_record", "r15")
SAT = os.path.join(S.ROOT, "exp_record", "sat")
AUD = os.path.join(HERE, "..", "figs_data", "interp")
ETOPO = os.path.join(S.DATA_A, "basemap_etopo", "etopo1_asia_2min.nc")
GRIDS = S.GRIDS
SHORT = dict(S.NAMES, djk="Danjiangkou basin")
LEVELS = [("G1s2", "1/4", "G1s2_{}.json", "r15/g1s2_nosat.npz"), ("G1s4", "1/16", "G1s4_{}.json", "r15/g1s4_nosat.npz"),
          ("G1s8", "1/64", "G1s8_{}.json", "r15/g1s8_nosat.npz"), ("G2", "None", "EB3_{}.json", "r15/g2_nosat.npz")]
LEADS, LLAB = ["d1", "d2-3", "d4-7", "d8-15"], ["1", "2–3", "4–7", "8–15"]
VARS = [("Precip.", 0, "precip"), ("Temp.", 1, "temp"), ("Wind", 2, "wind")]
TERMS = [("sm", "Moisture"), ("olr", "OLR"), ("both", "Both")]
WINDOWS = [("d16-30", "16–30"), ("d31-64", "31–64")]
GAUGES = [("baihe", "Baihe"), ("wangjiaba", "Wangjiaba"), ("bantai", "Bantai"), ("lutaizi", "Lutaizi")]
RUNS = [("full1", "satellites"), ("sm1", "moisture only"), ("baserep", "new seeds")]
WMM, HMM = S.COL2 / S.MM, 101.0
INK, FS = N.INK, N.SMALL


def axmm(fig, x, top, w, h):
    return fig.add_axes([x / WMM, (HMM - top - h) / HMM, w / WMM, h / HMM])


def msss(g, lv):
    if lv == "G0":
        f = os.path.join(R15, "DENSE_djk.json") if g == "djk" else os.path.join(SAT, f"DENSE_sat1_{g}.json")
        return json.load(open(f))["results"]["simple_terrain.npz"]["msss"]
    _, _, f, key = next(L for L in LEVELS if L[0] == lv)
    return json.load(open(os.path.join(R15, f.format(g))))["results"][key]["msss"]


def increase(g, lv, grp, v):
    """MSE increase of the forecast without satellites over the full network (%), as in Fig. 4."""
    return 100 * ((1 - msss(g, lv)[grp][v]) / (1 - msss(g, "G0")[grp][v]) - 1)


def subs(g):
    f = os.path.join(R15, "SUBS_djk.json") if g == "djk" else os.path.join(SAT, f"SUBS_{g}.json")
    return json.load(open(f))["groups"]


def relief():
    """Mean within-cell standard deviation of ETOPO1 land elevation over the valid cells of each grid (m)."""
    with netcdf_file(ETOPO, "r", mmap=False) as h:
        names = list(h.variables)
        la = [k for k in names if k.lower().startswith("lat")][0]
        lo = [k for k in names if k.lower().startswith("lon")][0]
        zk = [k for k in names if len(h.variables[k].shape) == 2][0]
        elat, elon = np.array(h.variables[la][:], float), np.array(h.variables[lo][:], float)
        Z = np.array(h.variables[zk][:], float)
    out = {}
    for g in GRIDS:
        a = np.load(os.path.join(AUD, f"A_{g}.npz"))
        m, lat, lon = a["mask"].astype(bool), a["lat"].astype(float), a["lon"].astype(float)
        sds = []
        for i, y in enumerate(lat):
            r = (elat >= y - 0.125) & (elat < y + 0.125)
            for j, x in enumerate(lon):
                if m[i, j]:
                    blk = Z[np.ix_(r, (elon >= x - 0.125) & (elon < x + 0.125))]
                    blk = blk[blk > -50]
                    if blk.size:
                        sds.append(blk.std())
        out[g] = float(np.mean(sds))
    return out


def tiles(fig, x, top, M, cmap, norm, tw, th, fmt=None, dots=None):
    """One block of tiles (rows x columns), values printed with `fmt`, dots on the tiles in `dots` (with a printed
    value, the dot sits right of it)."""
    nr, nc = M.shape
    ax = axmm(fig, x, top, nc * tw, nr * th)
    ax.imshow(M, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest", extent=[-0.5, nc - 0.5, nr - 0.5, -0.5])
    for i in range(1, nr):
        ax.axhline(i - 0.5, color="white", lw=0.6)
    for j in range(1, nc):
        ax.axvline(j - 0.5, color="white", lw=0.6)
    for i in range(nr):
        for j in range(nc):
            rgb = np.array(cmap(norm(np.clip(M[i, j], norm.vmin, norm.vmax)))[:3])
            col = "white" if rgb @ [0.299, 0.587, 0.114] < 0.5 else INK
            if fmt is not None:
                ax.text(j - (0.1 if dots is not None else 0.0), i, fmt(M[i, j]), ha="center", va="center", fontsize=FS,
                        color=col)
            if dots is not None and dots[i, j]:
                ax.plot(j + (0.38 if fmt is not None else 0.0), i, "o", ms=1.5, mfc=col, mec=col, mew=0, zorder=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(nr - 0.5, -0.5)
    return ax


def cbar(fig, x, top, w, cmap, norm, ticks, labels, title):
    cax = axmm(fig, x, top, w, 1.3)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, orientation="horizontal", ticks=ticks)
    cb.ax.set_xticklabels(labels)
    cb.ax.tick_params(labelsize=FS, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.set_label(title, fontsize=FS, labelpad=1.0)


def main():
    S.setup()
    fig = plt.figure(figsize=(S.COL2, HMM * S.MM))
    cap = fig.add_axes([0, 0, 1, 1])                       # a millimetre layer for heads, labels, and captions
    cap.set_xlim(0, WMM)
    cap.set_ylim(HMM, 0)
    cap.axis("off")
    txt = lambda x, y, s, **k: cap.text(x, y, s, fontsize=k.pop("fontsize", FS), color=INK, **k)  # noqa: E731

    # ---------------------------------------------------------------- (a) gauge loss by lead, median of the grids
    tw, th, top_a, x0 = 4.9, 3.8, 9.4, 16.0
    seq, snorm = S.GAUGE_SEQ, Normalize(0, 40)
    for r, (_, lab, _, _) in enumerate(LEVELS):
        txt(x0 - 0.9, top_a + (r + 0.5) * th, lab, ha="right", va="center")
    txt(x0 - 0.9, top_a - 0.9, "None, 1 → 8–15", ha="right", va="bottom")
    for b, (head, v, _) in enumerate(VARS):
        M = np.array([[np.median([increase(g, lv, grp, v) for g in GRIDS]) for grp in LEADS] for lv, _, _, _ in LEVELS])
        xb = x0 + b * (4 * tw + 2.4)
        tiles(fig, xb, top_a, M, seq, snorm, tw, th, fmt=lambda z: f"{z:.0f}" if abs(z) >= 0.5 else "0")
        txt(xb + 2 * tw, top_a - 4.3, head, ha="center", va="bottom")
        txt(xb + 2 * tw, top_a - 0.9, f"{max(M[-1, 0], 0):.0f}% → {max(M[-1, -1], 0):.0f}%", ha="center",
            va="bottom", fontweight="bold")              # no gauges: day 1 -> days 8-15, the point of the block
        for c, ll in enumerate(LLAB):
            txt(xb + (c + 0.5) * tw, top_a + 4 * th + 0.6, ll, ha="center", va="top")
    wa = 3 * 4 * tw + 2 * 2.4
    txt(x0 + wa / 2, top_a + 4 * th + 3.3, "Lead (days)", ha="center", va="top")
    cbar(fig, x0 + 3.0, top_a + 4 * th + 8.2, wa - 6.0, seq, snorm, [0, 10, 20, 30, 40], ["0", "10", "20", "30", "≥40"],
         "MSE increase over the full network (%), median of 8 grids")

    # ---------------------------------------------------------------- (b) the no-gauge loss against terrain relief
    rel = relief()
    xr = np.array([rel[g] for g in GRIDS])
    lt = np.array([increase(g, "G2", "d1", 1) for g in GRIDS])
    lw_ = np.array([increase(g, "G2", "d1-15", 2) for g in GRIDS])
    bx = axmm(fig, 91.0, 5.6, 33.0, 26.4)
    rho_t, p_t = spearmanr(xr, lt)
    rho_w, p_w = spearmanr(xr, lw_)
    bx.plot(xr, lt, "o", ms=4.0, mfc=S.NET[0], mec=S.dark(S.NET[0], 0.7), mew=0.4, ls="none",
            label=rf"temperature, day 1, $\rho$ {rho_t:.2f}")
    bx.plot(xr, lw_, "s", ms=3.4, mfc="white", mec=S.C["gauge"], mew=0.9, ls="none",
            label=rf"wind, days 1–15, $\rho$ {rho_w:.2f}")
    place = {"huaihe": (0, -2.6, "center", "top"), "songhua": (8, 1.4, "left", "bottom"),
             "minjiang": (0, -2.8, "center", "top"), "djk": (0, -2.6, "right", "top")}
    for g, (dx, dy, ha, va) in place.items():                # orientation: the extremes of relief and loss
        i = GRIDS.index(g)
        bx.text(xr[i] + dx, lt[i] + dy, "Danjiangkou" if g == "djk" else S.NAMES[g], fontsize=FS, ha=ha, va=va,
                color=INK)
    bx.set_xlim(0, 270)
    bx.set_ylim(0, 62)
    bx.set_xticks([0, 100, 200])
    bx.set_yticks([0, 20, 40])
    bx.set_xlabel("Relief: elevation SD in a cell (m)", labelpad=1)
    bx.set_ylabel("MSE increase, no gauges (%)", labelpad=1)
    bx.legend(loc="upper left", fontsize=FS, frameon=False, handlelength=0.9, handletextpad=0.35, borderaxespad=0.05,
              labelspacing=0.25)
    bx.text(266, 1.6, "loss grows with relief", fontsize=FS, ha="right", va="bottom", fontweight="bold", color=INK)
    bx.tick_params(labelsize=FS)

    # ---------------------------------------------------------------- (d) streamflow: change of NSE against the base run
    ftw, fth, top_d, xd = 6.2, 2.0, 9.4, 154.2
    rows, dots, labs = [], [], []
    for st, name in GAUGES:
        base = json.load(open(os.path.join(SAT, f"FLOW_{st}_base.json")))["results"]["gefs"]
        for run, rl in RUNS:
            r = json.load(open(os.path.join(SAT, f"FLOW_{st}_{run}.json")))["results"]["gefs"]
            rows.append([100 * (r[grp]["nse"] - base[grp]["nse"]) for grp in LEADS])
            if run == "baserep":                             # base against new seeds: lower MSE of the new seeds
                c = json.load(open(os.path.join(SAT, f"FREP2_{st}.json")))["results"]
                dots.append([c[grp]["p_a_not_better"] > 0.95 for grp in LEADS])
            else:
                c = json.load(open(os.path.join(SAT, f"FCMP_{st}_{run}_base.json")))["results"]
                dots.append([c[grp]["p_a_not_better"] < 0.05 for grp in LEADS])
            labs.append((name, rl))
    F = np.array(rows)
    fdiv = S.DIV.reversed()                                  # navy = higher NSE, a gain
    fnorm = TwoSlopeNorm(0, -3, 3)
    gg = 0.9                                                 # one block per gauge, a gap between the gauges
    for k in range(len(GAUGES)):
        yk = top_d + k * (3 * fth + gg)
        tiles(fig, xd, yk, F[3 * k:3 * k + 3], fdiv, fnorm, ftw, fth,
              fmt=lambda z: (f"{z:+.1f}" if abs(z) >= 0.05 else "0").replace("-", "−"), dots=np.array(dots[3 * k:3 * k + 3]))
        for i in range(3):
            txt(xd - 0.9, yk + (i + 0.5) * fth, labs[3 * k + i][1], ha="right", va="center")
        name = labs[3 * k][0]
        txt(xd - 14.4, yk + 1.5 * fth, name, ha="right", va="center", fontweight="bold" if name == "Baihe" else "normal")
    for c, ll in enumerate(LLAB):
        txt(xd + (c + 0.5) * ftw, top_d - 0.7, ll, ha="center", va="bottom")
    txt(xd + 2 * ftw, top_d - 3.6, "Lead (days)", ha="center", va="bottom")
    txt(xd + 4 * ftw, 1.2, f"Baihe, day 1: {F[0, 0]:+.1f} vs seeds {F[2, 0]:+.1f}".replace("-", "−"), ha="right", va="top",
        fontweight="bold")
    cbar(fig, xd - 4.0, top_d + 12 * fth + 3 * gg + 3.0, 4 * ftw + 4.0, fdiv, fnorm, [-3, 0, 3], ["−3", "0", "+3"],
         r"$\Delta$NSE ($\times10^{-2}$); • $p<0.05$")

    # ---------------------------------------------------------------- (c) subseasonal satellite terms per grid
    stw, sth, top_c, xc = 4.3, 2.9, 59.4, 27.0
    dnorm = TwoSlopeNorm(0, -3, 3)
    for i, g in enumerate(GRIDS):
        txt(xc - 0.9, top_c + (i + 0.5) * sth, SHORT[g], ha="right", va="center")
    tot = {}
    for b, (head, _, vk) in enumerate(VARS):
        xb = xc + b * (6 * stw + 2.8)
        M = np.array([[1e4 * subs(g)[w]["var"][vk]["vs_ctrl"][k]["diff"] for w, _ in WINDOWS for k, _ in TERMS]
                      for g in GRIDS])
        D = np.array([[(subs(g)[w]["var"][vk]["vs_ctrl"][k]["diff"] < 0
                        and subs(g)[w]["var"][vk]["vs_ctrl"][k]["p_not_better"] < 0.05)
                       for w, _ in WINDOWS for k, _ in TERMS] for g in GRIDS])
        tot[vk] = D
        tiles(fig, xb, top_c, M, S.DIV, dnorm, stw, sth, dots=D)
        txt(xb + 3 * stw, top_c - 4.4, head, ha="center", va="bottom")
        txt(xb + 3 * stw, top_c - 0.9, f"• {int(D.sum())} of {D.size}", ha="center", va="bottom", fontweight="bold")
        for h, (_, wl) in enumerate(WINDOWS):
            txt(xb + (3 * h + 1.5) * stw, top_c + 8 * sth + 0.6, wl, ha="center", va="top")
        for c in range(6):
            txt(xb + (c + 0.5) * stw, top_c + 8 * sth + 3.4, TERMS[c % 3][1], ha="center", va="top", rotation=90)
    txt(xc - 0.9, top_c + 8 * sth + 0.6, "Days", ha="right", va="top")
    ws = 3 * 6 * stw + 2 * 2.8
    kx = xc + ws + 10.0                                      # the colour scale and the verdict, right of the tiles
    cbar(fig, kx, top_c + 4.0, 52.0, S.DIV, dnorm, [-3, 0, 3], ["−3", "0", "+3"],
         r"$\Delta$MSE against the trend control ($\times10^{-4}$)")
    pt = tot["precip"] | tot["temp"]
    best = max(int(pt[:, k::3].sum(axis=0).max()) for k in range(3))   # most grids one term improves, P or T
    txt(kx, top_c + 13.0, r"• significantly lower error, $p<0.05$", ha="left", va="center")
    txt(kx, top_c + 16.4, "criterion fixed before the run: one term,", ha="left", va="center")
    txt(kx, top_c + 19.6, "precipitation or temperature, 5 of 8 grids", ha="left", va="center")
    txt(kx, top_c + 23.2, f"met by no term: at most {best} of 8 grids", ha="left", va="center", fontweight="bold")

    # ---------------------------------------------------------------- captions below each subfigure
    S.subcap_text(cap, x0 + wa / 2, 46.8, "a", "Gauge loss by lead")
    S.subcap_text(cap, 107.5, 46.8, "b", "Loss against terrain relief")
    S.subcap_text(cap, xd + 2 * ftw - 6.0, 46.8, "d", "Streamflow change")
    S.subcap_text(cap, xc + ws / 2, HMM - 3.4, "c", "Satellite terms, days 16–64")
    print(f"relief (m): {dict((g, round(v)) for g, v in rel.items())}")
    print(f"Spearman relief vs T day 1: {rho_t:.2f} (p {p_t:.3f}); vs W days 1-15: {rho_w:.2f} (p {p_w:.3f})")
    print(f"subseasonal significant gains: { {k: int(v.sum()) for k, v in tot.items()} }, P or T best term: {best}")
    os.makedirs(S.OUT, exist_ok=True)
    N.save(fig, os.path.join(S.OUT, "fig_leads_flow"))


if __name__ == "__main__":
    main()
