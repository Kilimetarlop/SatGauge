"""Paper B experimental design (Fig. 3), two columns (author review 2026-11-23: "B的Fig. 3. 信息可以再多一点，现在有很多
无意义的矩形，导致信息密度不足，C内的图标也没有标定简短名称"). Every mark carries a design fact of Sections II-III, and
nothing is repeated per cell. Redrawn at caption-size text (author review 2026-11-23, house rule H-22): fewer and shorter
words, the refit arms stacked as rows, details the text states (window weights, data flags) no longer drawn.
  A  Clock calibration: the satellite product z, the calibration line a(E) through the six reanalysis windows, the
     asymmetry a_z read off at the estimated day end E_z, and the lag l_z = 1 d.
  B  Gauge networks: one lattice per network with its name, step s, and spacing; the key says what the cells mean.
  C  Host forecast. Left, the reads matrix: rows are the inputs (icon and short name) with their role in the design,
     columns are the three terms with their model; a tile says what a term reads. Right, the refits: the three arms as
     rows, with their seeds, and the two changes they define; below, the satellite windows of the decoder on the day
     axis, which ends one day before the last gauge day.
  D  Significance: null pairs of seeds 6-17 (four ensembles, six pairs per grid) give the false-positive rate of the
     three tests, each with what it resamples and its decision; the changes on one axis, theta = 2 sigma_0, and the
     gain rule.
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
W, H = S.COL2 / S.MM, 70.0
DASH = D0.DASH
FILL, EDGE, BASE = D0.FILL, D0.EDGE, D0.BASE
PCS = ("#F4F1EC", "#8C7B6B")                               # large-scale patterns: gauge and reanalysis together
txt, seg, arrow, box = D0.txt, D0.seg, D0.arrow, D0.box
HAIR = "#D0D0D0"
YB = 68.3                                                  # baseline of the step badges


def step(ax, x, y, n, title):
    ax.add_patch(Rectangle((x - 1.6, y - 1.6), 3.2, 3.2, fc=INK, ec=INK, lw=0.4, zorder=8))
    ax.text(x, y - 0.05, str(n), fontsize=N.SMALL, ha="center", va="center", color="white", fontweight="bold",
            zorder=9)
    txt(ax, x + 2.6, y, title, ha="left")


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
    step(ax, 3.0, YB, "A", "Clock calibration")
    yc = 55.9
    box(ax, 2.6, yc - 3.3, 7.6, 6.6, FILL["sat"], EDGE["sat"])
    D0.icon_satellite(ax, 6.4, yc + 0.4)
    txt(ax, 6.4, yc - 4.3, r"satellite $\mathbf{z}$", va="top")
    arrow(ax, (10.8, yc), (13.8, yc))
    px0, px1, py0, py1 = 17.0, 37.0, 50.6, 62.2
    E = lambda e: px0 + (e + 18.0) / 48.0 * (px1 - px0)        # noqa: E731  window end (h) -> mm
    A = lambda a: py0 + (a + 0.6) / 1.5 * (py1 - py0)          # noqa: E731  asymmetry -> mm
    a_of = lambda e: 0.034 * e + 0.02                           # noqa: E731  schematic calibration line
    arrow(ax, (px0, py0), (px1 + 1.0, py0), lw=0.45)
    arrow(ax, (px0, py0), (px0, py1 + 0.6), lw=0.45)
    wins = (-12, -6, 0, 6, 12, 18)                              # the six reanalysis windows of known end
    p0, p1 = np.array([E(-15), A(a_of(-15))]), np.array([E(22), A(a_of(22))])
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    cuts = [np.array([E(e), A(a_of(e))]) for e in wins]
    r_ = 0.8                                                    # the line stops short of every dot
    ends = [p0] + [q for c in cuts for q in (c - r_ * u, c + r_ * u)] + [p1]
    for a_, b_ in zip(ends[0::2], ends[1::2]):
        seg(ax, [a_[0], b_[0]], [a_[1], b_[1]], lw=0.9, color=S.C["reanalysis"], z=5)
    for e in wins:
        seg(ax, [E(e)] * 2, [py0, py0 - 0.6], lw=0.4)
        ax.plot(E(e), A(a_of(e)), "o", ms=3.8, mfc=S.C["reanalysis"], mec=S.dark(S.C["reanalysis"], 0.7), mew=0.3,
                zorder=6)
    for e, lab in ((-12, "−12"), (0, "0"), (18, "+18")):
        txt(ax, E(e), py0 - 0.9, lab, va="top")
    txt(ax, E(18) + 3.4, py0 - 0.9, r"$E$ (h)", ha="left", va="top")
    e_sat = 10.0                                                # one product's read-off, inside the range 9.5-14 h
    a_sat = a_of(e_sat)
    seg(ax, [px0, E(e_sat)], [A(a_sat)] * 2, lw=0.6, ls=DASH, color=S.C["satellite"], z=6)
    arrow(ax, (E(e_sat), A(a_sat)), (E(e_sat), py0 + 0.15), lw=0.6, ls=DASH, color=S.C["satellite"], z=6)
    txt(ax, E(e_sat) + 0.5, py0 + 1.2, r"$\hat{E}_z$", ha="left", va="bottom")
    txt(ax, px0 + 0.7, A(a_sat) + 0.4, r"$a_z$", ha="left", va="bottom")
    txt(ax, px0 + 0.7, py1 + 0.6, r"asymmetry $a$", ha="left", va="bottom")
    txt(ax, E(22) + 0.8, A(a_of(22)), "6 reanalysis windows", ha="left", va="center")
    lx = 53.2                                                    # the lag box
    box(ax, lx - 10.6, 51.3, 21.2, 7.5, "white", EDGE["sat"], lw=0.55)
    arrow(ax, (px1 + 1.6, 55.0), (lx - 10.9, 55.0))
    txt(ax, lx, 56.6, r"$\hat{E}_z$ = 9.5–14 h")
    txt(ax, lx, 53.1, r"lag $\ell_z$ = 1 d", fontweight="bold")

    # =============================================================== B: gauge networks
    step(ax, 67.5, YB, "B", "Gauge networks")
    kx = 99.4                                                    # key of the lattice cells, right of the head
    box(ax, kx, YB - 0.8, 1.6, 1.6, S.C["gauge"], S.dark(S.C["gauge"]), lw=0.3, z=6)
    txt(ax, kx + 2.3, YB, "kept cell", ha="left")
    box(ax, kx + 14.6, YB - 0.8, 1.6, 1.6, "white", "#9A9A9A", lw=0.3, z=6)
    txt(ax, kx + 16.9, YB, "inverse-distance fill", ha="left")
    NX = [73.3 + 14.6 * i for i in range(5)]
    nets = [("Full", 1, "0.25°"), (r"1/4, $s=2$", 2, "0.5°"), (r"1/16, $s=4$", 4, "1°"), (r"1/64, $s=8$", 8, "2°"),
            ("None", None, "climatology")]
    for x, (nm, st, sp) in zip(NX, nets):
        S.lattice(ax, x - 6.0, 58.6, 12.0, 5.0, st)
        txt(ax, x, 56.9, nm, va="top")
        txt(ax, x, 53.6, sp, va="top")
    yb_ = 49.6                                                   # every network enters every refit
    seg(ax, [NX[0] - 6.0, NX[0] - 6.0, NX[-1] + 6.0, NX[-1] + 6.0], [yb_ + 0.7, yb_, yb_, yb_ + 0.7], lw=0.45)

    # =============================================================== C: host forecast and its refits
    cx0, cx1, cy0, cy1 = 1.2, 139.2, 1.0, 43.8
    box(ax, cx0, cy0, cx1 - cx0, cy1 - cy0, "#FAFAFA", "#4A4A4A", lw=0.6, z=2)
    step(ax, 3.0, cy1 - 2.0, "C", "Host forecast")
    # ---- reads matrix: which term reads which input, over which days
    TX, TW, TH = [50.5, 64.5, 78.5], 12.5, 3.9
    for x, h1, h2 in zip(TX, ["observation", "reanalysis", "decoder"], ["ridge", "conv. net", "perceptron"]):
        txt(ax, x, 39.6, h1)
        txt(ax, x, 36.4, h2)
    rows = [("sat", r"satellites $\mathbf{z}$", "by arm", {2: "1–30 d"}, True),
            ("gauge", r"recent gauges $\tilde{\mathbf{x}}$", "by network",
             {0: "14–400 d", 1: "last day", 2: "1, 7 d"}, False),
            ("pcs", "national patterns", "fixed", {0: "leading"}, False),
            ("rea", "reanalysis", "fixed", {1: r"day $t_0{-}1$"}, False),
            ("nwp", "forecast model", "fixed", {2: "3 leads"}, False),
            ("ter", "terrain", "fixed", {2: "each cell"}, False)]
    RY0, RH = 32.0, 4.6
    txt(ax, 3.4, 36.4, "input", ha="left")
    txt(ax, 36.0, 36.4, "in the design")
    for i in range(1, len(rows)):
        y = RY0 - (i - 0.5) * RH
        seg(ax, [3.2, TX[2] + TW / 2], [y, y], lw=0.25, color=HAIR, z=3)
    for i, (key, name, role, reads, dashed) in enumerate(rows):
        y = RY0 - i * RH
        in_chip(ax, 5.6, y, key, dashed=dashed)
        txt(ax, 9.5, y, name, ha="left")
        txt(ax, 36.0, y, role, fontweight="bold" if role != "fixed" else "normal")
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
    gx = 86.6                                                    # aligned satellites from A, down the gutter
    seg(ax, [lx, lx, gx, gx], [51.6, 44.9, 44.9, RY0], lw=0.6, ls=DASH)
    arrow(ax, (gx, RY0), (TX[2] + TW / 2 + 0.1, RY0), lw=0.6, ls=DASH)

    # ---- the refits: three arms as rows, each with its seeds
    ax0, ax1, ay, ah = 88.5, 130.3, [35.4, 30.6, 25.8], 4.4
    arrow(ax, (104.0, yb_), (104.0, ay[0] + ah / 2 + 0.1), lw=0.6)
    txt(ax, 105.4, 46.6, "refit per network and grid", ha="left")
    arms = [("satellites", (0, 1, 2), r"$\mathbf{z}$ at lag 1 d", FILL["sat"], EDGE["sat"], "white", EDGE["sat"]),
            ("no satellites", (0, 1, 2), "reference", "#FFFFFF", "#4A4A4A", "white", "#4A4A4A"),
            ("no satellites", (3, 4, 5), "seeds differ", "#F3F3F3", "#7F7F7F", "#E2E2E2", "#4A4A4A")]
    for y, (nm, sd, role, tint, edge, sfc, sec) in zip(ay, arms):
        box(ax, ax0, y - ah / 2, ax1 - ax0, ah, tint, edge, lw=0.5, z=3)
        txt(ax, ax0 + 0.8, y, nm, ha="left", fontweight="bold" if nm == "satellites" else "normal")
        for k, s_ in enumerate(sd):
            xq = 106.6 + k * 3.3
            box(ax, xq - 1.45, y - 1.45, 2.9, 2.9, sfc, sec, lw=0.45, z=6)
            txt(ax, xq, y - 0.3, str(s_))
        txt(ax, 116.6, y, role, ha="left")
    for (ya_, yb2), lab in (((ay[0], ay[1]), r"$\Delta$"), ((ay[1], ay[2]), r"$\Delta_0$")):   # the two changes
        y0_, y1_ = ya_ - 0.25, yb2 + 0.25
        seg(ax, [ax1 + 0.3, ax1 + 1.1, ax1 + 1.1, ax1 + 0.3], [y0_, y0_, y1_, y1_], lw=0.5)
        txt(ax, ax1 + 1.8, (ya_ + yb2) / 2, lab, ha="left")
    seg(ax, [ax1 + 5.0, 139.9, 139.9], [ay[1], ay[1], 10.0], lw=0.5)  # both changes go onto the axis of D
    arrow(ax, (139.9, 10.0), (150.0, 10.0), lw=0.5)

    # ---- the satellite windows of the decoder on the day axis
    txt(ax, 88.8, 18.6, r"decoder reads $\mathbf{z}$ as window means", ha="left")
    xr, dd = 136.5, 1.05                                         # right end = end of day t0-1; mm per day
    xd = lambda j: xr - dd * j                                   # noqa: E731  left edge of day t0-j
    ya_d = 6.0
    seg(ax, [xd(31), xr], [ya_d, ya_d], lw=0.45)
    for j in range(0, 32):
        seg(ax, [xd(j)] * 2, [ya_d, ya_d - (0.7 if j in (1, 8, 31) else 0.4)], lw=0.3)
    for j, lab in ((31, r"$t_0{-}31$"), (8, r"$t_0{-}8$"), (1, r"$t_0{-}1$")):
        txt(ax, xd(j) + dd / 2, ya_d - 0.9, lab, va="top")
    box(ax, xd(1), ya_d, dd, 9.4, "#E9E9E9", "none", lw=0, z=3)  # the last gauge day: not yet closed for z
    txt(ax, xd(1) + dd / 2, ya_d + 9.8, "lag", va="bottom")
    for name, y, wins_ in (("SM: 3, 30 d", 13.6, [30, 3]), ("rain: 1, 3, 7 d", 9.6, [7, 3, 1])):
        txt(ax, 88.8, y, name, ha="left")
        for k, n in enumerate(wins_):                            # window of the last n admissible days, nested
            x0 = xd(n + 1)
            ax.add_patch(Rectangle((x0, y - 0.8), xd(1) - x0, 1.6, fc=S.C["satellite"], alpha=0.22 + 0.24 * k,
                                   ec="none", zorder=4 + k))
            ax.add_patch(Rectangle((x0, y - 0.8), xd(1) - x0, 1.6, fc="none", ec=EDGE["sat"], lw=0.4, zorder=8))

    # =============================================================== D: significance under retraining
    dx0, dx1 = 141.2, 181.2
    step(ax, dx0 + 1.5, YB, "D", "Significance")
    ens = [(148.0, 63.4, (6, 7, 8)), (166.0, 63.4, (9, 10, 11)), (148.0, 57.8, (12, 13, 14)),
           (166.0, 57.8, (15, 16, 17))]                          # null pairs: seeds 6-17 in four ensembles
    for i in range(4):                                           # the six pairs between four ensembles, edge to edge
        for j in range(i + 1, 4):
            (xa, ya_), (xb, yb) = ens[i][:2], ens[j][:2]
            dx_, dy_ = xb - xa, yb - ya_
            t = min(6.0 / abs(dx_) if dx_ else np.inf, 1.7 / abs(dy_) if dy_ else np.inf)
            seg(ax, [xa + t * dx_, xb - t * dx_], [ya_ + t * dy_, yb - t * dy_], lw=0.5, color="#7F7F7F", z=3)
    for x, y, sd in ens:
        ax.add_patch(FancyBboxPatch((x - 6.0, y - 1.7), 12.0, 3.4, boxstyle="round,pad=0,rounding_size=0.6",
                                    fc="#EEEEEE", ec="#7F7F7F", lw=0.45, zorder=5))
        for k, s_ in enumerate(sd):
            txt(ax, x + (k - 1) * 3.6, y - 0.05, str(s_), z=9)
    txt(ax, dx0 + 0.6, 53.6, "null pairs: no seed shared,", ha="left")
    txt(ax, dx0 + 0.6, 50.4, "6 per grid, 48 in all", ha="left")
    arrow(ax, (dx0 + 2.0, 48.6), (dx0 + 2.0, 44.2), lw=0.5)
    txt(ax, dx0 + 3.4, 46.4, "false-positive rate", ha="left")
    tests = [("start bootstrap", r"$p<0.05$", "10-start blocks", False),
             ("two-level bootstrap", r"$p<0.05$", "seeds, then start blocks", False),
             ("threshold rule", r"$\theta=2\sigma_0$", r"$\Delta<-\theta$ and $p<0.05$", True)]
    for k, (nm, rule, how, ours) in enumerate(tests):            # each test: decision and what it resamples
        top = 43.2 - k * 7.6
        box(ax, dx0, top - 7.0, dx1 - dx0, 7.0, "white", "#4A4A4A", lw=0.7 if ours else 0.4, z=5)
        txt(ax, dx0 + 0.8, top - 2.1, nm, ha="left", fontweight="bold" if ours else "normal")
        txt(ax, dx1 - 0.8, top - 2.1, rule, ha="right")
        txt(ax, dx0 + 0.8, top - 5.0, how, ha="left")
    ya, zero, band = 7.6, 166.0, 6.5                             # the axis of the change
    arrow(ax, (dx0 + 0.4, ya), (178.9, ya), lw=0.5)
    txt(ax, 179.3, ya, r"$\Delta$", ha="left")
    xx = np.linspace(-1.7, 1.7, 80)                              # seed changes: sigma_0 = theta / 2
    yy = ya + 5.4 * np.exp(-xx ** 2 / 0.5)
    ax.fill_between(zero + xx * band, ya, yy, color="#DADADA", lw=0, zorder=3)
    ax.plot(zero + xx * band, yy, color="#7F7F7F", lw=0.5, zorder=4)
    box(ax, zero - band, ya - 1.2, 2 * band, 1.2, S.NOISE, "none", lw=0, z=2)
    box(ax, dx0 + 0.4, ya - 1.2, zero - band - dx0 - 0.4, 1.2, FILL["sat"], "none", lw=0, z=2)
    seg(ax, [zero, zero], [ya, ya - 1.2], lw=0.5)
    seg(ax, [zero - band, zero - band, zero + band, zero + band], [ya + 6.0, ya + 6.6, ya + 6.6, ya + 6.0], lw=0.45)
    txt(ax, zero, ya + 7.0, r"$\pm\theta$", va="bottom")
    ax.add_patch(Polygon([(zero - 4.4, ya + 3.0), (zero - 2.4, ya + 3.0), (zero - 3.4, ya + 0.3)], closed=True,
                         fc=S.C["satellite"], ec=EDGE["sat"], lw=0.4, zorder=8))
    txt(ax, dx0 + 0.4, 3.6, r"gain: $\Delta<-\theta$ and $p<0.05$", ha="left", fontweight="bold")

    S.save(fig, "fig_design_v2")


if __name__ == "__main__":
    main()
