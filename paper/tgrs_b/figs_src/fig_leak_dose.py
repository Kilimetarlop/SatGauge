"""Paper B, day-boundary leak (validation, R15 EB1).
(a) Day-1 MSE change when ERA5 24-h precipitation and water-vapour windows ending E h after the gauge day are added to
    the final decoder, 8 grids; grey band = 2 sigma of retraining noise at day 1 (EB2); satellite inputs (UTC days)
    at lag 0 sit at E = +12 h and at lag 1 at E = -12 h.
(b) Lag-correlation asymmetry r(d+1) - r(d-1) of the ERA5 window precipitation with gauge precipitation (calibration
    lines, fit span), and the satellite precipitation asymmetry projected onto them.
(c) Lag correlation of the satellite day and of the ERA5 windows E = 0 and E = +12 h with gauge days d-1, d, d+1
    (bars: mean of the 8 grids; dots: the grids).
Paper B's colours (author review 2026-11-21): reanalysis teal, satellites navy; no dumbbell form."""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style_b as S  # noqa: E402
import nature_style as N  # noqa: E402

R15 = os.path.join(S.ROOT, "exp_record", "r15")
SAT = os.path.join(S.ROOT, "exp_record", "sat")
OUT = os.path.join(HERE, "..", "figs")
GRIDS = ["djk", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
OFFS = [-12, -6, 0, 6, 12, 18]
SIG_D1 = 4.03                                    # SD of day-1 null differences, 3-seed arms (EB2), x 1e-3


def sat_d1(g):
    """day-1 MSE change of satellite soil moisture + precipitation at lag 0 and lag 1 (x 1e-3)"""
    if g == "djk":
        b = json.load(open(os.path.join(R15, "DENSE_djk.json")))["bootstrap_vs_ref"]
        return 1e3 * b["simple_terrain_sat.npz"]["d1"]["diff"], 1e3 * b["simple_terrain_sat1.npz"]["d1"]["diff"]
    b0 = json.load(open(os.path.join(SAT, f"DENSE_sat_{g}.json")))["bootstrap_vs_ref"]["simple_terrain_sat.npz"]
    b1 = json.load(open(os.path.join(SAT, f"DENSE_sat1_{g}.json")))["bootstrap_vs_ref"]["simple_terrain_sat1.npz"]
    return 1e3 * b0["d1"]["diff"], 1e3 * b1["d1"]["diff"]


def sat_lag(g):
    f = os.path.join(R15, "audit", "r15", "A_djk.npz") if g == "djk" else os.path.join(R15, "audit", "interp", f"A_{g}.npz")
    return np.nanmean(np.load(f)["satpr_lag_corr"], axis=1)                      # lags -1, 0, +1


def main():
    S.setup()
    names = dict(S.GRID_NAMES, djk="Danjiangkou basin")
    fig = plt.figure(figsize=(S.COL2, 2.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.1, 0.8], wspace=0.33, left=0.065, right=0.978, bottom=0.236, top=0.734)
    green, sky, ink = S.C["reanalysis"], S.C["satellite"], N.INK
    thin = "#9FD3CA"                                 # one line per grid, light teal

    # (a) dose-response
    ax = fig.add_subplot(gs[0])
    ax.axhspan(-2 * SIG_D1, 2 * SIG_D1, color="#E6E6E6", lw=0, zorder=0)
    ax.axhline(0, color=ink, lw=0.6)
    ax.plot([0, 0], [-11.5, 3.2], color="#7F7F7F", lw=0.6, ls=(0, (2, 2)))   # ends below the callout
    allv = []
    for g in GRIDS:
        b = json.load(open(os.path.join(R15, f"EB1_{g}.json")))["bootstrap_vs_ref"]
        v = [1e3 * b[f"r15/eb1_e{E:+03d}.npz"]["d1"]["diff"] for E in OFFS]
        allv.append(v)
        ax.plot(OFFS, v, color=thin, lw=0.6, zorder=2)
    med = np.median(allv, axis=0)
    ax.plot(OFFS, med, "-o", color=green, lw=1.3, ms=4.2, mec=S.dark(green), mew=0.4, zorder=4)
    rng = np.random.default_rng(3)
    for g in GRIDS:
        s0, s1 = sat_d1(g)
        j = rng.uniform(-1.2, 1.2, 2)
        ax.plot(12 + j[0], s0, "o", ms=4.0, mfc=sky, mec=S.dark(sky), mew=0.4, zorder=5)
        ax.plot(-12 + j[1], s1, "o", ms=4.0, mfc="white", mec=sky, mew=0.9, zorder=5)
    ax.set_xticks(OFFS)
    ax.set_xticklabels([f"{e:+d}".replace("-", "−") if e else "0" for e in OFFS])
    ax.set_xlim(-15, 21)
    ax.set_ylim(-29, 16.5)
    ax.set_xlabel(r"Window end after the gauge day, $E$ (h)")
    ax.set_ylabel(r"Day-1 $\Delta$MSE ($\times10^{-3}$)")
    top = ax.secondary_xaxis("top")
    top.set_xticks(OFFS)
    top.set_xticklabels([str(max(0, e)) for e in OFFS])
    top.tick_params(labelsize=N.SMALL, pad=1)
    top.set_xlabel("Overlap with the day-1 target (h)", fontsize=N.SMALL, labelpad=2)
    ax.text(20.5, 2 * SIG_D1 - 0.6, "day-1 noise", fontsize=N.SMALL, color=N.INK, va="top", ha="right")
    # the point of the panel (author review 2026-11-23): the leak grows with the overlap; aligned inputs leave it
    ax.annotate("unaligned: spurious gain,\nas a 12-h overlap", xy=(11.0, -9.0), xytext=(6.0, -19.5), fontsize=N.SMALL,
                fontweight="bold", ha="right", va="center", color=N.INK, linespacing=1.1,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=N.INK, mutation_scale=6, shrinkA=0, shrinkB=1.5))
    lag1 = np.array([sat_d1(g)[1] for g in GRIDS])
    ax.text(-14.6, 12.6, f"aligned: {(np.abs(lag1) <= 2 * SIG_D1).sum()} of {len(lag1)} inside the noise",
            fontsize=N.SMALL, fontweight="bold", ha="left", va="center", color=N.INK)
    S.ptitle(ax, "a", "First-day change against the window end", dy=21)
    hs = [plt.Line2D([], [], color=thin, lw=0.6, label="ERA5 windows, each grid"),
          plt.Line2D([], [], color=green, marker="o", ms=4.0, mec=S.dark(green), mew=0.4, lw=1.3, label="ERA5 windows, median"),
          plt.Line2D([], [], marker="o", ls="", ms=4.0, mfc=sky, mec=S.dark(sky), mew=0.4, label="Satellite, UTC day (lag 0)"),
          plt.Line2D([], [], marker="o", ls="", ms=4.0, mfc="white", mec=sky, mew=0.9, label="Satellite, aligned (lag 1)")]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=N.SMALL, frameon=False,
               handlelength=1.4, borderaxespad=0.1, columnspacing=1.2)        # one key line over the row

    # (b) calibration of the lag-correlation asymmetry
    ax = fig.add_subplot(gs[1])
    ax.axhline(0, color=ink, lw=0.6)
    ax.plot([0, 0], [-0.52, 0.5], color="#7F7F7F", lw=0.6, ls=(0, (2, 2)))
    ehat = []
    for g in GRIDS:
        w = json.load(open(os.path.join(R15, f"EB1win_{g}.json")))["offsets_h"]
        asy = np.array([o["pr"]["1"] - o["pr"]["-1"] for o in w])
        ax.plot(OFFS, asy, color=thin, lw=0.6, zorder=2)
        r = sat_lag(g)
        sa = r[2] - r[0]
        e = float(np.interp(sa, asy, OFFS))
        ehat.append(e)
        ax.plot(e, sa, "o", ms=4.0, mfc=sky, mec=S.dark(sky), mew=0.4, zorder=5)
    ax.axvspan(min(ehat), max(ehat), color=S.LIGHT["satellite"], lw=0, zorder=1)
    ax.axvline(12, color=sky, lw=0.8, ls=(0, (3, 1.5)), zorder=1)
    ax.text(12.6, -0.42, "UTC day\n(12 h)", fontsize=N.SMALL, color=N.INK, va="bottom")
    ax.set_xticks(OFFS)
    ax.set_xticklabels([f"{e:+d}".replace("-", "−") if e else "0" for e in OFFS])
    ax.set_xlim(-15, 21)
    ax.set_ylim(-0.52, 0.74)
    ax.set_xlabel(r"Window end after the gauge day, $E$ (h)")
    ax.set_ylabel(r"Asymmetry $a=r(+1)-r(-1)$")
    ax.text(-14.3, 0.66, f"satellite day ends\n{min(ehat):.1f}–{max(ehat):.1f} h after\nthe gauge day", fontsize=N.SMALL,
            va="top", linespacing=1.05)
    S.ptitle(ax, "b", "Calibration of the day end", dy=21)

    # (c) lag profiles
    ax = fig.add_subplot(gs[2])
    lags = np.array([-1, 0, 1])
    prof = {0: [], 12: []}
    sat = []
    for g in GRIDS:
        w = {o["E"]: o for o in json.load(open(os.path.join(R15, f"EB1win_{g}.json")))["offsets_h"]}
        for e in prof:
            prof[e].append([w[e]["pr"][str(l)] for l in lags])
        sat.append(sat_lag(g))
    series = [(np.array(prof[0]), r"ERA5, $E=0$", "white", green), (np.array(prof[12]), r"ERA5, $E=+12$ h", green, S.dark(green, 0.7)),
              (np.array(sat), "Satellite, UTC day", sky, S.dark(sky, 0.7))]
    rng = np.random.default_rng(5)
    for k, (V, lab, fc, ec) in enumerate(series):         # grouped bars, the grids as dots
        xx = lags + (k - 1) * 0.27
        ax.bar(xx, V.mean(0), width=0.25, color=fc, ec=ec, lw=0.6, label=lab, zorder=2)
        for j in range(3):
            ax.plot(xx[j] + rng.uniform(-0.06, 0.06, len(V)), V[:, j], "o", ms=1.8, mfc="white", mec=N.INK, mew=0.35,
                    zorder=3)
    ax.axhline(0, color=N.INK, lw=0.5)
    ax.set_xticks(lags)
    ax.set_xticklabels([r"$d-1$", r"$d$", r"$d+1$"])
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-0.05, 1.32)
    ax.set_yticks([0, 0.4, 0.8])
    ax.set_xlabel("Gauge day")
    ax.set_ylabel("Correlation")
    ax.legend(loc="upper left", fontsize=N.SMALL, frameon=False, handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
    S.ptitle(ax, "c", "Lag correlation with gauge days", dy=21)
    os.makedirs(OUT, exist_ok=True)
    N.save(fig, os.path.join(OUT, "fig_leak_dose"))


if __name__ == "__main__":
    main()
