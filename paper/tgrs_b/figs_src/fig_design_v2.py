"""Paper B experimental design (Fig. 3), two columns (author review 2026-11-23: "B的Fig. 3. 信息可以再多一点，现在有很多
无意义的矩形，导致信息密度不足，C内的图标也没有标定简短名称"). Every mark carries a design fact of Sections II-III, and
nothing is repeated per cell:
  A  Clock calibration: the satellite product z on UTC days, the calibration line a(E) through the six reanalysis
     windows (E = -12 ... +18 h), the asymmetry a_z read off at the estimated day end E_z, and the lag l_z = 1 d.
  B  Gauge networks: one lattice per network with its name, spacing, and step s; the key says what the cells mean.
  C  Host forecast. Left, the reads matrix: rows are the inputs (icon and short name) with their role in the design,
     columns are the three terms with their model; a tile says what a term reads. Right, the refits: the three arms
     drawn once, with their seeds, and the two changes they define; below, the satellite windows of the decoder on
     the day axis, which ends one day before the last gauge day.
  D  Significance: null pairs of seeds 6-17 (four ensembles, six pairs per grid) give the false-positive rate of the
     three tests, each with what it resamples and its decision; the satellite change and the seed changes on one
     axis, theta = 2 sigma_0, the first-day band 2 sigma_1, and the gain rule.
Paper B's grammar: square tiles, B's colours, black text and connectors; symbols are those of paper B's text.
Schematic: no result is drawn (the curve, the band, and the marker are illustrations)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

import fig_design as D0  # noqa: E402  primitives and icons of paper B's design figure
import nature_style as N  # noqa: E402
import style_b as S  # noqa: E402

INK = N.INK
W, H = S.COL2 / S.MM, 66.0
DASH = D0.DASH
FILL, EDGE, BASE = D0.FILL, D0.EDGE, D0.BASE
PCS = ("#F4F1EC", "#8C7B6B")                               # large-scale patterns: gauge and reanalysis together
txt, seg, arrow, box, step = D0.txt, D0.seg, D0.arrow, D0.box, D0.step
HAIR = "#D0D0D0"


def colours(key):
    return PCS if key == "pcs" else (FILL[key], EDGE[key])


def icon_pcs(ax, cx, cy, k=1.0, z=7):
    """Large-scale patterns: a dipole of two anomaly centres."""
    ax.add_patch(Ellipse((cx - 0.95 * k, cy), 1.7 * k, 1.25 * k, fc=FILL["gauge"], ec=EDGE["gauge"], lw=0.35, zorder=z))
    ax.add_patch(Ellipse((cx + 0.95 * k, cy), 1.7 * k, 1.25 * k, fc=FILL["rea"], ec=EDGE["rea"], lw=0.35, zorder=z))


def in_chip(ax, cx, cy, key, dashed=False, w=5.0, h=3.4):
    """Input chip: the icon of the source in its own fill and dark edge."""
    fc, ec = colours(key)
    box(ax, cx - w / 2, cy - h / 2, w, h, fc, ec, lw=0.5, ls=DASH if dashed else "-", z=6)
    if key == "gauge":
        D0.icon_lattice(ax, cx, cy, w=3.0, h=1.8, z=7)
    elif key == "sat":
        D0.icon_satellite(ax, cx, cy + 0.25, k=0.52, z=7)
    elif key == "rea":
        D0.icon_contours(ax, cx, cy, k=0.62, z=7)
    elif key == "nwp":
        D0.icon_plume(ax, cx, cy, k=0.6, z=7)
    elif key == "ter":
        D0.icon_terrain(ax, cx, cy, k=0.62, z=7)
    else:
        icon_pcs(ax, cx, cy, k=0.95)


def main():
    S.setup()
    fig = plt.figure(figsize=(S.COL2, H * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # =============================================================== A: clock calibration
    step(ax, 3.0, 64.2, "A", "Clock calibration")
    yc = 51.6
    box(ax, 2.0, yc - 3.4, 7.8, 6.8, FILL["sat"], EDGE["sat"])
    D0.icon_satellite(ax, 5.9, yc + 0.4)
    txt(ax, 5.9, yc - 4.2, r"satellite $\mathbf{z}$", va="top")
    txt(ax, 5.9, yc - 6.5, "UTC days", va="top")
    arrow(ax, (10.3, yc), (13.6, yc))
    px0, px1, py0, py1 = 17.0, 41.0, 46.8, 59.4
    E = lambda e: px0 + (e + 18.0) / 48.0 * (px1 - px0)        # noqa: E731  window end (h) -> mm
    A = lambda a: py0 + (a + 0.6) / 1.5 * (py1 - py0)          # noqa: E731  asymmetry -> mm
    a_of = lambda e: 0.034 * e + 0.02                           # noqa: E731  schematic calibration line
    arrow(ax, (px0, py0), (px1 + 1.0, py0), lw=0.45)
    arrow(ax, (px0, py0), (px0, py1 + 0.8), lw=0.45)
    wins = (-12, -6, 0, 6, 12, 18)                              # the six reanalysis windows of known end
    p0, p1 = np.array([E(-15), A(a_of(-15))]), np.array([E(22), A(a_of(22))])
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    cuts = [np.array([E(e), A(a_of(e))]) for e in wins]
    r_ = 0.85                                                   # the line stops short of every dot
    ends = [p0] + [q for c in cuts for q in (c - r_ * u, c + r_ * u)] + [p1]
    for a_, b_ in zip(ends[0::2], ends[1::2]):
        seg(ax, [a_[0], b_[0]], [a_[1], b_[1]], lw=0.9, color=S.C["reanalysis"], z=5)
    for e in wins:
        seg(ax, [E(e)] * 2, [py0, py0 - 0.6], lw=0.4)
        ax.plot(E(e), A(a_of(e)), "o", ms=4.0, mfc=S.C["reanalysis"], mec=S.dark(S.C["reanalysis"], 0.7), mew=0.3,
                zorder=6)
    for e, lab in ((-12, "−12"), (0, "0"), (18, "+18")):
        txt(ax, E(e), py0 - 1.0, lab, va="top")
    e_sat = 10.0                                                # one product's read-off, inside the range 9.5-14 h
    a_sat = a_of(e_sat)
    seg(ax, [px0, E(e_sat)], [A(a_sat)] * 2, lw=0.6, ls=DASH, color=S.C["satellite"], z=6)
    arrow(ax, (E(e_sat), A(a_sat)), (E(e_sat), py0 + 0.15), lw=0.6, ls=DASH, color=S.C["satellite"], z=6)
    txt(ax, E(e_sat) + 0.5, py0 + 1.3, r"$\hat{E}_z$", ha="left", va="bottom")
    txt(ax, px0 + 0.7, A(a_sat) + 0.4, r"$a_z$", ha="left", va="bottom")
    txt(ax, px0 + 0.7, py1 + 0.5, r"asymmetry $a=r(+1)-r(-1)$", ha="left", va="bottom")
    txt(ax, px1 + 0.6, py0 - 1.0, r"$E$ (h)", ha="right", va="top")
    txt(ax, E(22) + 0.8, A(a_of(22)), "6 reanalysis windows", ha="left", va="center")
    lx = px1 + 13.7                                              # the lag box
    box(ax, lx - 7.1, yc - 3.1, 14.2, 6.2, "white", EDGE["sat"], lw=0.55)
    arrow(ax, (px1 + 2.4, yc), (lx - 7.4, yc))
    txt(ax, lx, yc + 1.2, r"$\hat{E}_z$ = 9.5–14 h")
    txt(ax, lx, yc - 1.4, r"lag $\ell_z$ = 1 d", fontweight="bold")

    # =============================================================== B: gauge networks
    step(ax, 72.4, 64.2, "B", "Gauge networks")
    kx = 103.0                                                   # key of the lattice cells
    box(ax, kx, 63.4, 1.6, 1.6, S.C["gauge"], S.dark(S.C["gauge"]), lw=0.3, z=6)
    txt(ax, kx + 2.3, 64.2, "kept cell", ha="left")
    box(ax, kx + 11.6, 63.4, 1.6, 1.6, "white", "#9A9A9A", lw=0.3, z=6)
    txt(ax, kx + 13.9, 64.2, "inverse-distance fill", ha="left")
    NX = [78.95 + 13.4 * i for i in range(5)]
    nets = [("Full", 1, "0.25°", "every cell"), ("1/4", 2, "0.5°", r"$s=2$"), ("1/16", 4, "1°", r"$s=4$"),
            ("1/64", 8, "2°", r"$s=8$"), ("None", None, r"no $\tilde{\mathbf{x}}$", "climatology")]
    for x, (nm, st, sp, sx) in zip(NX, nets):
        S.lattice(ax, x - 5.6, 56.0, 11.2, 5.0, st)
        txt(ax, x, 54.0, nm)
        txt(ax, x, 51.5, sp)
        txt(ax, x, 49.0, sx)
    yb_ = 46.8                                                   # every network enters every refit
    seg(ax, [NX[0] - 5.6, NX[0] - 5.6, NX[-1] + 5.6, NX[-1] + 5.6], [yb_ + 0.7, yb_, yb_, yb_ + 0.7], lw=0.45)

    # =============================================================== C: host forecast and its refits
    cx0, cx1, cy0, cy1 = 1.5, 139.5, 1.0, 42.6
    box(ax, cx0, cy0, cx1 - cx0, cy1 - cy0, "#FAFAFA", "#4A4A4A", lw=0.6, z=2)
    step(ax, 3.0, cy1 - 1.8, "C", "Host forecast")
    # ---- reads matrix: which term reads which input, over which days
    TX, TW, TH = [40.4, 51.7, 63.6], 9.4, 3.8
    txt(ax, TX[1], cy1 - 1.8, "fitted in turn on residuals")
    for x, h1, h2 in zip(TX, ["observation", "reanalysis", "decoder"], ["ridge", "convolutional", "perceptron"]):
        txt(ax, x, 38.4, h1)
        txt(ax, x, 36.0, h2)
    rows = [("sat", r"satellites $\mathbf{z}$", "by arm", {2: "1–30 d"}, True),
            ("gauge", r"recent gauges $\tilde{\mathbf{x}}$", "by network",
             {0: "14–400 d", 1: "last day", 2: "1, 7 d"}, False),
            ("pcs", "large-scale patterns", "fixed", {0: "national"}, False),
            ("rea", "reanalysis", "fixed", {1: r"day $t_0{-}1$"}, False),
            ("nwp", "forecast model", "fixed", {2: "3 leads"}, False),
            ("ter", "terrain", "fixed", {2: "each cell"}, False)]
    RY0, RH = 32.2, 4.85
    txt(ax, 3.4, 36.0, "input", ha="left")
    txt(ax, 29.6, 36.0, "in the design")
    for i in range(1, len(rows)):
        y = RY0 - (i - 0.5) * RH
        seg(ax, [3.2, TX[2] + TW / 2], [y, y], lw=0.25, color=HAIR, z=3)
    for i, (key, name, role, reads, dashed) in enumerate(rows):
        y = RY0 - i * RH
        in_chip(ax, 5.6, y, key, dashed=dashed)
        txt(ax, 8.9, y, name, ha="left")
        txt(ax, 29.6, y, role, fontweight="bold" if role != "fixed" else "normal")
        for j, x in enumerate(TX):
            if j in reads:                                       # this term reads this input, over these days
                fc, ec = colours(key)
                box(ax, x - TW / 2, y - TH / 2, TW, TH, fc, ec, lw=0.5, ls=DASH if dashed else "-", z=5)
                txt(ax, x, y, reads[j], z=9)
    yo = RY0 - (len(rows) - 1) * RH - TH / 2 - 1.1               # the three terms add to the climatology
    for x in TX:
        seg(ax, [x, x], [yo + 1.1, yo], lw=0.45)
    seg(ax, [TX[0], TX[-1]], [yo, yo], lw=0.45)
    arrow(ax, (TX[0], yo), (TX[0] - 3.4, yo), lw=0.45)
    txt(ax, TX[0] - 3.9, yo, r"$\hat{\mathbf{y}}$ = climatology + three terms", ha="right")
    gx = 70.2                                                    # aligned satellites from A, down the gutter
    seg(ax, [lx, lx, gx, gx], [yc - 3.1, 43.9, 43.9, RY0], lw=0.6, ls=DASH)
    arrow(ax, (gx, RY0), (TX[2] + TW / 2 + 0.1, RY0), lw=0.6, ls=DASH)

    # ---- the refits: three arms, drawn once
    CX, CW, ct, cb = [82.5, 105.75, 129.0], 19.0, 38.4, 28.0
    arrow(ax, (CX[1], yb_), (CX[1], ct + 0.15), lw=0.6)
    txt(ax, CX[1] + 1.4, 44.6, "refit for every network and grid", ha="left")
    arms = [("satellites", (0, 1, 2), r"with $\mathbf{z}$ at lag 1 d", "#EEF2F9", EDGE["sat"], FILL["sat"], EDGE["sat"]),
            ("no satellites", (0, 1, 2), "reference", "#FFFFFF", "#4A4A4A", "white", "#4A4A4A"),
            ("no satellites", (3, 4, 5), "only seeds differ", "#F3F3F3", "#7F7F7F", "#E2E2E2", "#4A4A4A")]
    for c, (nm, sd, role, tint, edge, sfc, sec) in zip(CX, arms):
        box(ax, c - CW / 2, cb, CW, ct - cb, tint, edge, lw=0.5, z=3)
        txt(ax, c, 36.6, nm, fontweight="bold" if nm == "satellites" else "normal")
        txt(ax, c - 2.4, 33.0, "seeds", ha="right")
        for k, s_ in enumerate(sd):
            xq = c - 0.6 + k * 2.9
            box(ax, xq - 1.2, 31.8, 2.4, 2.4, sfc, sec, lw=0.45, z=6)
            txt(ax, xq, 32.95, str(s_))
        txt(ax, c, 29.6, role)
    yk = 25.6                                                    # the two changes of every network and grid
    seg(ax, [CX[0], CX[0], CX[1] - 0.6, CX[1] - 0.6], [cb, yk, yk, cb], lw=0.5)
    seg(ax, [CX[1] + 0.6, CX[1] + 0.6, CX[2], CX[2]], [cb, yk, yk, cb], lw=0.5)
    m0, m1 = (CX[0] + CX[1]) / 2, (CX[1] + CX[2]) / 2
    txt(ax, m0, yk - 0.6, r"satellite change $\Delta$", va="top")
    txt(ax, m1, yk - 0.6, r"seed change $\Delta_0$", va="top")
    txt(ax, m0, yk - 3.1, "same seeds: paired", va="top")
    txt(ax, m1, yk - 3.1, "retraining noise", va="top")
    arrow(ax, (m1 + 7.4, yk - 1.9), (157.6, 9.6), lw=0.5)          # both changes go onto the axis of D

    # ---- the satellite windows of the decoder on the day axis
    txt(ax, 73.0, 16.4, r"decoder inputs from $\mathbf{z}$: mean anomalies over windows", ha="left")
    xr, dd = 137.0, 1.4                                          # right end = end of day t0-1; mm per day
    xd = lambda j: xr - dd * j                                   # noqa: E731  left edge of day t0-j
    ya_d = 4.4
    seg(ax, [xd(31), xr], [ya_d, ya_d], lw=0.45)
    for j in range(0, 32):
        seg(ax, [xd(j)] * 2, [ya_d, ya_d - (0.7 if j in (1, 8, 31) else 0.4)], lw=0.3)
    for j, lab in ((31, r"$t_0{-}31$"), (8, r"$t_0{-}8$"), (1, r"$t_0{-}1$")):
        txt(ax, xd(j) + dd / 2, ya_d - 0.9, lab, va="top")
    box(ax, xd(1), ya_d, dd, 8.4, "#E9E9E9", "none", lw=0, z=3)  # the last gauge day: not yet closed for z
    txt(ax, xd(1) + dd / 2, ya_d + 8.9, "lag", va="bottom")
    groups = [("soil moisture: 3, 30 d", 11.6, [30, 3], "+ share of the last 3 d with data", 9.3),
              ("precipitation: 1, 3, 7 d", 6.6, [7, 3, 1], "on √rate, + last-day data flag", 6.6)]
    for name, y, wins, note, yn in groups:
        txt(ax, 73.0, y, name, ha="left")
        for k, n in enumerate(wins):                             # window of the last n admissible days, nested
            x0 = xd(n + 1)
            ax.add_patch(Rectangle((x0, y - 0.8), xd(1) - x0, 1.6, fc=S.C["satellite"], alpha=0.22 + 0.24 * k,
                                   ec="none", zorder=4 + k))
            ax.add_patch(Rectangle((x0, y - 0.8), xd(1) - x0, 1.6, fc="none", ec=EDGE["sat"], lw=0.4, zorder=8))
        txt(ax, xd(31), yn, note, ha="left")

    # =============================================================== D: significance under retraining
    dx0, dx1 = 141.2, 181.4
    step(ax, dx0 + 1.4, 64.2, "D", "Significance")
    ens = [(dx0 + 5.2, 57.6, (6, 7, 8)), (dx0 + 17.4, 57.6, (9, 10, 11)), (dx0 + 5.2, 50.2, (12, 13, 14)),
           (dx0 + 17.4, 50.2, (15, 16, 17))]                     # null pairs: seeds 6-17 in four ensembles
    for i in range(4):                                           # the six pairs between four ensembles, edge to edge
        for j in range(i + 1, 4):
            (xa, ya_), (xb, yb) = ens[i][:2], ens[j][:2]
            dx_, dy_ = xb - xa, yb - ya_
            t = min(4.7 / abs(dx_) if dx_ else np.inf, 1.5 / abs(dy_) if dy_ else np.inf)
            seg(ax, [xa + t * dx_, xb - t * dx_], [ya_ + t * dy_, yb - t * dy_], lw=0.5, color="#7F7F7F", z=3)
    for x, y, sd in ens:
        ax.add_patch(FancyBboxPatch((x - 4.7, y - 1.5), 9.4, 3.0, boxstyle="round,pad=0,rounding_size=0.6",
                                    fc="#EEEEEE", ec="#7F7F7F", lw=0.45, zorder=5))
        for k, s_ in enumerate(sd):
            txt(ax, x + (k - 1) * 2.8, y - 0.05, str(s_), z=9)
    for k, lab in enumerate(["null pairs:", "no seed shared,", "6 per grid,", "48 in all"]):
        txt(ax, dx0 + 24.6, 58.0 - k * 2.5, lab, ha="left")
    arrow(ax, (dx0 + 11.3, 48.1), (dx0 + 11.3, 45.5), lw=0.5)
    txt(ax, dx0 + 12.6, 46.8, "false-positive rate of three tests", ha="left")
    tests = [("start bootstrap", r"$p<0.05$", "blocks of 10 starts, 2000 times", False),
             ("two-level bootstrap", r"$p<0.05$", "seeds in each ensemble, start blocks", False),
             ("threshold rule", r"$\Delta<-\theta$ and $p<0.05$", r"start bootstrap and $\theta=2\sigma_0$", True)]
    for k, (nm, rule, how, ours) in enumerate(tests):            # each test: decision and what it resamples
        y = 41.0 - k * 7.2
        box(ax, dx0, y - 3.1, dx1 - dx0, 6.2, "white", "#4A4A4A", lw=0.7 if ours else 0.4, z=5)
        txt(ax, dx0 + 0.8, y + 1.35, nm, ha="left", fontweight="bold" if ours else "normal")
        txt(ax, dx1 - 0.8, y + 1.35, rule, ha="right")
        txt(ax, dx0 + 0.8, y - 1.35, how, ha="left")
    ya, zero, band = 7.0, 167.0, 7.0                             # the axis of the change
    arrow(ax, (dx0 + 0.2, ya), (179.4, ya), lw=0.5)
    txt(ax, 179.9, ya, r"$\Delta$", ha="left")
    xx = np.linspace(-1.7, 1.7, 80)                              # seed changes: sigma_0 = theta / 2
    yy = ya + 5.6 * np.exp(-xx ** 2 / 0.5)
    ax.fill_between(zero + xx * band, ya, yy, color="#DADADA", lw=0, zorder=3)
    ax.plot(zero + xx * band, yy, color="#7F7F7F", lw=0.5, zorder=4)
    box(ax, zero - band, ya - 1.2, 2 * band, 1.2, S.NOISE, "none", lw=0, z=2)
    box(ax, dx0 + 0.2, ya - 1.2, zero - band - dx0 - 0.2, 1.2, FILL["sat"], "none", lw=0, z=2)
    seg(ax, [zero, zero], [ya, ya - 1.2], lw=0.5)
    txt(ax, zero, ya - 1.6, "0", va="top")
    seg(ax, [zero - band, zero - band, zero + band, zero + band], [ya + 6.4, ya + 7.0, ya + 7.0, ya + 6.4], lw=0.45)
    txt(ax, zero, ya + 7.4, r"$\pm\theta$, $\theta=2\sigma_0$ of seed changes", va="bottom")
    txt(ax, zero + band + 0.5, ya + 3.4, "day 1:\n" + r"$\pm2\sigma_1$", ha="left", linespacing=1.0)
    ax.add_patch(Polygon([(zero - 4.4, ya + 3.0), (zero - 2.4, ya + 3.0), (zero - 3.4, ya + 0.3)], closed=True,
                         fc=S.C["satellite"], ec=EDGE["sat"], lw=0.4, zorder=8))
    txt(ax, dx0 + 0.6, ya - 1.6, r"gain: $\Delta<-\theta$ and $p<0.05$", ha="left", va="top", fontweight="bold")

    S.save(fig, "fig_design_v2")


if __name__ == "__main__":
    main()
