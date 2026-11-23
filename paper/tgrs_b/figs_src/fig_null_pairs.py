"""Paper B, significance under training noise (validation, R15 EB2), in paper B's grammar (author review 2026-11-21:
"两个论文的图太相似了，你做出差异化，而且我很讨厌哑铃图": no dot-and-whisker rows, no capped error bars).
(a) Dot histogram of the 48 null pairs (two disjoint three-seed ensembles of the same decoder, 6 per grid): MSE
    difference over days 1-15, one dot per pair; pairs that the start bootstrap calls significant are filled and
    outlined in the annotation red; grey band = training-noise threshold theta = 2.6e-3 (fixed in R11 from earlier
    seeds).
(b) Unit counts: of the 48 null pairs, the pairs each test calls significant (filled squares), by lead group; the
    threshold rule is defined over days 1-15. The nominal rate is 5%, 2.4 of 48 pairs. Bold: the proposed threshold
    rule and the lowest rate of each lead group, ties included.
(c) Spread of the null differences against the spread the start bootstrap assigns to one pair (bars)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import style_b as S  # noqa: E402
import nature_style as N  # noqa: E402

R15 = os.path.join(S.ROOT, "exp_record", "r15")
GRIDS = S.GRIDS
GROUPS = ["d1", "d2-3", "d4-7", "d8-15", "d1-15"]
GLAB = ["1", "2–3", "4–7", "8–15", "1–15"]
THETA = 2.6
WMM, HMM = S.COL2 / S.MM, 58.0
INK, MID, LIGHT = N.INK, "#7A7A7A", "#BDBDBD"


def axmm(fig, x, top, w, h):
    return fig.add_axes([x / WMM, (HMM - top - h) / HMM, w / WMM, h / HMM])


def main():
    S.setup()
    data = {g: json.load(open(os.path.join(R15, f"EB2_{g}.json")))["sizes"]["3"]["pairs"] for g in GRIDS}
    pairs = [p for g in GRIDS for p in data[g]]
    n = len(pairs)
    fig = plt.figure(figsize=(S.COL2, HMM * S.MM))

    # (a) dot histogram of the null differences
    ax = axmm(fig, 10.0, 10.0, 50.0, 32.0)
    bw = 0.4
    ax.axvspan(-THETA, THETA, color=S.NOISE, lw=0, zorder=0)
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
    d = np.array([1e3 * p["d1-15"]["diff"] for p in pairs])
    sig = np.array([bool(p["d1-15"]["boot_sig"]) for p in pairs])
    b = np.floor((d + THETA) / bw).astype(int)                # bins with edges on -theta and +theta
    order = np.lexsort((~sig, b))                          # significant pairs at the foot of each stack
    count = {}
    for i in order:
        k = count.get(b[i], 0)
        count[b[i]] = k + 1
        x = -THETA + (b[i] + 0.5) * bw
        if sig[i]:
            ax.plot(x, k + 0.5, "o", ms=5.6, mfc="#5A5A5A", mec=S.C["mark"], mew=0.9, zorder=3)
        else:
            ax.plot(x, k + 0.5, "o", ms=5.6, mfc="white", mec=MID, mew=0.6, zorder=3)
    top = max(count.values())
    inside = int((np.abs(d) < THETA).sum())                  # the point of the panel (author review 2026-11-23)
    ax.text(-3.3, top + 0.55, f"{inside} of {n} inside " + r"$\theta$,", ha="left", va="center", fontsize=N.SMALL,
            fontweight="bold")
    ax.text(-3.3, top - 0.75, f"{int(sig.sum())} called significant", ha="left", va="center", fontsize=N.SMALL,
            fontweight="bold")
    ax.set_xlim(-3.4, 3.4)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_ylim(0, top + 1.2)
    ax.set_yticks(range(0, top + 1, 2))
    ax.set_xlabel(r"$\Delta$MSE of a null pair, days 1–15 ($\times10^{-3}$)")
    ax.set_ylabel("Number of pairs")
    hs = [plt.Line2D([], [], marker="o", ls="", ms=4.6, mfc="#5A5A5A", mec=S.C["mark"], mew=0.9,
                     label=r"start bootstrap: $p<0.05$"),
          plt.Line2D([], [], marker="o", ls="", ms=4.6, mfc="white", mec=MID, mew=0.6, label="not significant"),
          plt.Rectangle((0, 0), 1, 1, fc=S.NOISE, ec="none", label=r"noise threshold $\theta$")]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=N.SMALL, frameon=False,
              handlelength=1.0, handletextpad=0.5, columnspacing=1.0, borderaxespad=0.15)   # above the plot
    S.ptitle(ax, "a", "Null pairs, days 1–15")

    # (b) unit counts: 48 squares per test and lead group, the pairs called significant filled
    bx = axmm(fig, 72.0, 2.0, 62.0, 40.0)
    bx.set_xlim(0, 62.0)
    bx.set_ylim(40.0, 0)
    bx.set_aspect("equal")
    bx.axis("off")
    sq, gp = 1.0, 0.2
    ww, wh = 8 * (sq + gp) - gp, 6 * (sq + gp) - gp
    x0, dx, y0, dy = 3.4, 12.2, 4.6, 12.3
    tests = [("boot_sig", "Start\nbootstrap", MID), ("hboot_sig", "Two-level\nbootstrap", LIGHT),
             ("theta_sig", "Threshold\nrule", INK)]
    # bold: the proposed rule and the lowest rate of each lead group, ties included (author review 2026-11-21)
    K = {key: {grp: sum(bool(p[grp].get(key, False)) for p in pairs) for grp in GROUPS} for key, _, _ in tests}
    best = {grp: min(K[key][grp] for key, _, _ in tests if key != "theta_sig" or grp == "d1-15") for grp in GROUPS}
    c4 = GROUPS.index("d1-15")                             # the one lead group all three tests share: read here
    bx.add_patch(Rectangle((x0 + c4 * dx - 1.0, y0 - 2.9), ww + 2.0, 3 * dy + 0.9, fc=S.LIGHT["nwp"], ec="none",
                           zorder=0))
    for c, lab in enumerate(GLAB):
        bx.text(x0 + c * dx + ww / 2, y0 - 1.4, lab, ha="center", va="bottom", fontsize=N.SMALL)
    bx.text(x0 + 2 * dx + ww / 2, y0 - 4.4, "Lead days", ha="center", va="bottom", fontsize=N.SMALL)
    for r, (key, lab, col) in enumerate(tests):
        yt = y0 + r * dy
        bx.text(x0 - 1.6, yt + wh / 2, lab, ha="right", va="center", fontsize=N.SMALL, linespacing=1.0,
                fontweight="bold" if key == "theta_sig" else "normal")
        for c, grp in enumerate(GROUPS):
            xl = x0 + c * dx
            if key == "theta_sig" and grp != "d1-15":
                bx.text(xl + ww / 2, yt + wh / 2, "–", ha="center", va="center", fontsize=N.SMALL)
                continue
            k = sum(bool(p[grp][key]) for p in pairs)
            for u in range(n):
                i, j = divmod(u, 8)
                on = u < k
                bx.add_patch(Rectangle((xl + j * (sq + gp), yt + i * (sq + gp)), sq, sq, lw=0.25,
                                       fc=col if on else "white", ec=S.dark(col, 0.7) if on else "#C8C8C8"))
            bx.text(xl + ww / 2, yt + wh + 0.6, f"{100 * k / n:.0f}%", ha="center", va="top",
                    fontsize=N.TEXT if grp == "d1-15" else N.SMALL, fontweight="bold" if k == best[grp] else "normal")
    bx.text(x0 + 2 * dx + ww / 2, y0 + 3 * dy - 0.6, f"nominal rate 5%: 2.4 of {n} pairs", ha="center", va="top",
            fontsize=N.SMALL)
    S.subcap(bx, "b", "Pairs each test calls significant")

    # (c) spread of retraining against the spread of the start bootstrap
    cx = axmm(fig, 147.0, 4.0, 33.5, 38.0)
    x = np.arange(len(GROUPS))
    sd_null = [1e3 * np.sqrt(np.mean([p[g]["diff"] ** 2 for p in pairs])) for g in GROUPS]
    sd_boot = [1e3 * np.mean([p[g]["boot_sd"] for p in pairs]) for g in GROUPS]
    cx.bar(x - 0.2, sd_null, width=0.38, color=INK, ec=INK, lw=0.4, label="null differences", zorder=2)
    cx.bar(x + 0.2, sd_boot, width=0.38, color=LIGHT, ec=S.dark(LIGHT, 0.7), lw=0.4, label="start bootstrap",
           zorder=2)
    cx.set_xticks(x)
    cx.set_xticklabels(GLAB, rotation=40, ha="right", rotation_mode="anchor")
    cx.set_xlabel("Lead days")
    cx.set_ylabel(r"Standard deviation ($\times10^{-3}$)")
    cx.set_ylim(0, 4.7)
    ratio = np.array(sd_boot) / np.array(sd_null)              # the point: the bootstrap misses the seed spread
    cx.text(2.5, 2.95, "start bootstrap:", ha="center", va="center", fontsize=N.SMALL, fontweight="bold")
    cx.text(2.5, 2.6, f"{100 * ratio.min():.0f}–{100 * ratio.max():.0f}% of the spread", ha="center", va="center",
            fontsize=N.SMALL, fontweight="bold")
    cx.legend(loc="upper right", fontsize=N.SMALL, frameon=False, handlelength=1.0, borderaxespad=0.0)
    S.ptitle(cx, "c", "Spread of retraining")
    S.save(fig, "fig_null_pairs")


if __name__ == "__main__":
    main()
