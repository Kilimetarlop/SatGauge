"""Paper B experimental design (Fig. 3) as a design matrix (author review 2026-11-21: "两个论文的图太相似了，你做出差异化";
the earlier functional schematic repeated the four term cards of paper A's system figure).

The figure is drawn in paper B's own grammar: square tiles instead of rounded cards, the brown of the gauge networks,
the navy of the satellites, and a matrix instead of a card stack. The host forecast is one module.
  1  Clock calibration: the satellite tile, a calibration line of the lag asymmetry against the day end of
     reanalysis windows (teal), the satellite read off it at about 12 h, and the lag of one day; the aligned
     satellites enter the host forecast as an optional input (dashed).
  2  Gauge networks: five lattices, kept cells in brown, as the row heads of the matrix.
  3  Host forecast: one module with chips of what it reads, refitted for every network and grid; the matrix holds
     its ensembles of three seeds, the reference without satellites in the middle column, with satellites to the left
     and with new seeds to the right.
  4  Significance: the satellite change and the seed change are brackets onto one axis of the change, where the seed
     changes make the retraining-noise band and a gain must fall left of it.
Text and connectors are black; colours mark the sources alone. No result is drawn: the band and the marks are
schematic."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, Polygon, Rectangle  # noqa: E402

import style_b as S  # noqa: E402
import nature_style as N  # noqa: E402

INK = N.INK
W, H, Y0 = S.COL1 / S.MM, 80.0, 3.0                 # the drawing shows y from Y0 to H (mm)
DASH = (0, (1.8, 1.0))
FILL = {"gauge": S.LIGHT["gauge"], "sat": S.LIGHT["satellite"], "rea": S.LIGHT["reanalysis"], "nwp": S.LIGHT["nwp"],
        "ter": S.LIGHT["terrain"]}
EDGE = {"gauge": S.dark(S.C["gauge"]), "sat": S.dark(S.C["satellite"], 0.7), "rea": S.dark(S.C["reanalysis"], 0.7),
        "nwp": "#4A4A4A", "ter": S.dark(S.C["terrain"], 0.7)}
BASE = {"gauge": S.C["gauge"], "sat": S.C["satellite"], "rea": S.C["reanalysis"], "nwp": S.C["nwp"], "ter": "#CDBFAE"}
COLTINT = ["#EEF2F9", "#FFFFFF", "#F3F3F3"]                    # satellites, reference, new seeds


# ---------------------------------------------------------------------------------------------------- primitives
def txt(ax, x, y, s, size=N.SMALL, ha="center", va="center", z=9, **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=INK, zorder=z, **kw)


def seg(ax, xs, ys, lw=0.6, ls="-", z=4, color=INK):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", dash_capstyle="butt")


def arrow(ax, p, q, lw=0.6, ls="-", color=INK, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=5.0, lw=lw, color=color, ls=ls, shrinkA=0,
                                 shrinkB=0, zorder=z))


def box(ax, x, y, w, h, fc, ec, lw=0.55, ls="-", z=3):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, joinstyle="miter"))


def step(ax, x, y, n, title):
    ax.add_patch(Rectangle((x - 1.2, y - 1.2), 2.4, 2.4, fc=INK, ec=INK, lw=0.4, zorder=8))
    ax.text(x, y - 0.05, str(n), fontsize=N.SMALL, ha="center", va="center", color="white", fontweight="bold",
            zorder=9)
    txt(ax, x + 2.0, y, title, N.TEXT, ha="left")


# ---------------------------------------------------------------------------------------------------- icons
def icon_satellite(ax, cx, cy, k=1.0, z=6):
    d = EDGE["sat"]
    for x0 in (cx - 2.95 * k, cx + 0.95 * k):
        ax.add_patch(Rectangle((x0, cy - 0.55 * k), 2.0 * k, 1.1 * k, fc="white", ec=d, lw=0.4, zorder=z))
        seg(ax, [x0 + 1.0 * k] * 2, [cy - 0.55 * k, cy + 0.55 * k], lw=0.3, z=z + 1, color=d)
    ax.add_patch(Rectangle((cx - 0.75 * k, cy - 0.75 * k), 1.5 * k, 1.5 * k, fc=BASE["sat"], ec=d, lw=0.45, zorder=z + 1))
    for rr in (0.75, 1.35):
        ax.add_patch(Arc((cx, cy - 0.75 * k), 2 * rr * k, 2 * rr * k, theta1=240, theta2=300, ec=d, lw=0.4, zorder=z))


def icon_contours(ax, cx, cy, k=1.0, z=6):
    for a, b in ((4.9, 2.9), (3.2, 1.85), (1.5, 0.85)):
        ax.add_patch(Ellipse((cx, cy), a * k, b * k, angle=-12, fc="none", ec=EDGE["rea"], lw=0.4, zorder=z))


def icon_plume(ax, cx, cy, k=1.0, z=6):
    w, h = 4.6 * k, 2.6 * k
    x0, xm, x1 = cx - w / 2, cx - w / 2 + 0.38 * w, cx + w / 2
    seg(ax, [x0, xm], [cy, cy], lw=0.5, z=z, color=EDGE["nwp"])
    for dy in (h / 2, 0.0, -h / 2):
        seg(ax, [xm, x1], [cy, cy + dy], lw=0.5, z=z, color=EDGE["nwp"])
    ax.add_patch(Circle((x0, cy), 0.3, fc=EDGE["nwp"], ec=EDGE["nwp"], lw=0.3, zorder=z + 1))


def icon_terrain(ax, cx, cy, k=1.0, z=6):
    w, h = 4.8 * k, 2.6 * k
    pts = [(cx - w / 2, cy - h / 2), (cx - 0.18 * w, cy + h / 2), (cx + 0.05 * w, cy + 0.05 * h),
           (cx + 0.22 * w, cy + 0.32 * h), (cx + w / 2, cy - h / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc=BASE["ter"], ec=EDGE["ter"], lw=0.4, zorder=z))


def icon_lattice(ax, cx, cy, w=3.0, h=1.9, z=7):
    S.lattice(ax, cx - w / 2, cy - h / 2, w, h, 2, nr=2, nc=4, z=z, lw=0.35)


def chip(ax, x, y, key, w=4.4, h=3.3, dashed=False, z=6):
    """Input chip of the host forecast: the icon of the source in its own fill and dark edge; dashed when optional."""
    box(ax, x, y - h / 2, w, h, FILL[key], EDGE[key], lw=0.5, ls=DASH if dashed else "-", z=z)
    cx = x + w / 2
    if key == "gauge":
        icon_lattice(ax, cx, y, z=z + 1)
    elif key == "sat":
        icon_satellite(ax, cx, y + 0.3, k=0.55, z=z + 1)
    elif key == "rea":
        icon_contours(ax, cx, y, k=0.68, z=z + 1)
    elif key == "nwp":
        icon_plume(ax, cx, y, k=0.66, z=z + 1)
    else:
        icon_terrain(ax, cx, y, k=0.66, z=z + 1)


def ensemble(ax, cx, cy, fc, ec):
    """Three seeds of one configuration: three stacked forecast tiles."""
    tw, th, off = 4.6, 2.9, 0.6
    x0, y0 = cx - tw / 2 - off, cy - th / 2 - off
    for k in (2, 1, 0):
        box(ax, x0 + k * off, y0 + k * off, tw, th, fc, ec, lw=0.45, z=6 + (2 - k))


# ---------------------------------------------------------------------------------------------------- figure
def main():
    S.setup()
    fig = plt.figure(figsize=(S.COL1, (H - Y0) * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(Y0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    LX, LW = 1.6, 8.6                                    # lattice column
    CX = [33.6, 55.2, 76.8]                              # matrix columns: satellites, reference, new seeds
    CW = 21.6
    rows = [("Full", 1), ("1/4", 2), ("1/16", 4), ("1/64", 8), ("None", None)]
    RH, RT = 5.0, 44.6                                   # row height, top of the first row

    # ---------------- 1: clock calibration of the satellites
    step(ax, 2.8, 77.8, "A", "Clock calibration")
    yc = 69.4
    box(ax, 1.6, yc - 3.0, 7.4, 6.0, FILL["sat"], EDGE["sat"])
    icon_satellite(ax, 5.3, yc + 0.5)
    arrow(ax, (9.4, yc), (13.4, yc))
    px0, px1, py0, py1 = 16.0, 44.0, 65.4, 73.4          # calibration line: lag asymmetry against the day end
    E = lambda e: px0 + (e + 18.0) / 48.0 * (px1 - px0)   # noqa: E731  day end in h -> mm
    A = lambda a: py0 + (a + 0.6) / 1.5 * (py1 - py0)     # noqa: E731  asymmetry -> mm
    arrow(ax, (px0, py0), (px1 + 0.8, py0), lw=0.45)
    arrow(ax, (px0, py0), (px0, py1 + 0.8), lw=0.45)
    for e in (0, 12):
        seg(ax, [E(e)] * 2, [py0, py0 - 0.7], lw=0.45)
    txt(ax, E(0), py0 - 1.1, "0", va="top")
    seg(ax, [E(-14), E(26)], [A(-0.47), A(0.80)], lw=1.0, color=S.C["reanalysis"], z=5)
    a_sat = -0.47 + 26 * 1.27 / 40                     # the calibration line at 12 h
    seg(ax, [px0, E(12)], [A(a_sat)] * 2, lw=0.6, ls=DASH, color=S.C["satellite"], z=6)
    arrow(ax, (E(12), A(a_sat)), (E(12), py0 + 0.15), lw=0.6, ls=DASH, color=S.C["satellite"], z=6)
    txt(ax, E(12), py0 - 1.1, "12 h", va="top")
    txt(ax, px0 + 0.8, py1 + 0.3, "lag asymmetry", ha="left", va="bottom")
    txt(ax, px1 + 0.4, py0 - 1.1, "day end", ha="right", va="top")
    txt(ax, E(26) + 0.6, A(0.80), "reanalysis\nwindows", ha="left", va="center", linespacing=1.0)
    txt(ax, E(-4), A(a_sat) + 0.5, "satellite", ha="center", va="bottom")
    arrow(ax, (px1 + 8.0, yc), (px1 + 11.0, yc))
    box(ax, px1 + 11.4, yc - 2.0, 10.6, 4.0, "white", EDGE["sat"], lw=0.55)
    txt(ax, px1 + 16.7, yc - 0.05, "lag 1 d")
    xs_ = 83.8                                                         # aligned satellites, an optional input
    seg(ax, [px1 + 22.0, xs_], [yc, yc], lw=0.6, ls=DASH)

    # ---------------- 3: the host forecast, one module, and its inputs
    hx0, hx1, hy0, hy1 = 22.4, 87.6, 52.4, 61.2
    box(ax, hx0, hy0, hx1 - hx0, hy1 - hy0, "#F7F7F7", "#4A4A4A", lw=0.6)
    step(ax, hx0 + 2.0, hy1 - 2.0, "C", "Host forecast")
    ych = hy0 + 2.6
    box(ax, hx0 + 1.6, ych - 1.65, 7.4, 3.3, FILL["gauge"], EDGE["gauge"], lw=0.5, z=6)   # recent field of a network
    icon_lattice(ax, hx0 + 3.6, ych)
    txt(ax, hx0 + 7.2, ych, r"$\tilde{\mathbf{x}}$")
    for k, key in enumerate(["rea", "nwp", "ter"]):
        chip(ax, hx0 + 10.4 + k * 5.6, ych, key)
    chip(ax, xs_ - 2.2, ych, "sat", dashed=True)
    arrow(ax, (xs_, yc), (xs_, ych + 1.75), lw=0.6, ls=DASH)
    txt(ax, hx0 + 28.6, ych, "refit for every network and grid", ha="left")
    yb = 50.0                                                          # the bus into the three columns
    seg(ax, [CX[0], CX[2]], [yb, yb])
    seg(ax, [CX[1]] * 2, [hy0, yb])
    for c in CX:
        arrow(ax, (c, yb), (c, yb - 1.2))

    # ---------------- 2 and the matrix: networks by arms, ensembles of three seeds
    yh1, yh2 = 47.4, 45.4                                              # header row
    step(ax, 2.8, yh1 - 0.2, "B", "Gauge")
    txt(ax, 4.8, yh2 - 0.4, "networks", N.TEXT, ha="left")
    for c, tint in zip(CX, COLTINT):
        box(ax, c - CW / 2, RT - 5 * RH - 0.3, CW, 5 * RH + 4.9, tint, "none", lw=0, z=1)
    heads = [("Satellites", "seeds 0–2"), ("No satellites", "seeds 0–2"), ("No satellites", "new seeds 3–5")]
    for k, (c, (h1, h2)) in enumerate(zip(CX, heads)):
        txt(ax, c + (1.6 if k == 0 else 0.0), yh1, h1)
        txt(ax, c + (1.6 if k == 0 else 0.0), yh2 - 0.3, h2)
    icon_satellite(ax, CX[0] - 7.4, yh1 - 0.6, k=0.5)
    for i, (lab, st) in enumerate(rows):
        yc_ = RT - RH / 2 - i * RH
        S.lattice(ax, LX, yc_ - 1.7, LW, 3.4, st)
        txt(ax, LX + LW + 1.0, yc_, lab, ha="left")
        if i:                                                          # separators between the rows
            seg(ax, [LX, CX[2] + CW / 2], [yc_ + RH / 2] * 2, lw=0.25, color="#C8C8C8", z=2)
        for c, (fc, ec) in zip(CX, [(FILL["sat"], EDGE["sat"]), ("white", "#4A4A4A"), ("#E6E6E6", "#4A4A4A")]):
            ensemble(ax, c, yc_, fc, ec)

    # ---------------- 4: the two comparisons onto one axis of the change
    ybk = RT - 5 * RH - 1.4
    mids = []
    for (a_, b_), lab in (((CX[0], CX[1] - 0.6), r"satellite change $\Delta$"), ((CX[1] + 0.6, CX[2]), "seed change")):
        seg(ax, [a_, a_, b_, b_], [ybk + 1.0, ybk, ybk, ybk + 1.0], lw=0.5)
        txt(ax, (a_ + b_) / 2, ybk - 0.5, lab, va="top")
        mids.append((a_ + b_) / 2)
    step(ax, 2.8, 13.0, "D", "Significance")
    ya, zero, band = 7.4, 50.0, 9.0
    xs = np.linspace(-1, 1, 9)
    for x_, h_ in zip(xs, np.exp(-xs ** 2 / 0.32)):                  # seed changes: the retraining-noise band
        box(ax, zero + x_ * band - 0.85, ya, 1.7, 0.35 + 2.9 * h_, "#D0D0D0", "#8C8C8C", lw=0.3, z=3)
    box(ax, zero - band - 0.85, ya - 1.2, 2 * band + 1.7, 1.2, S.NOISE, "none", lw=0, z=2)
    box(ax, 6.0, ya - 1.2, zero - band - 0.85 - 6.0, 1.2, FILL["sat"], "none", lw=0, z=2)   # the gain zone
    arrow(ax, (5.0, ya), (85.6, ya), lw=0.5)
    txt(ax, 86.2, ya, r"$\Delta$", ha="left")
    seg(ax, [zero, zero], [ya, ya - 1.2], lw=0.5)
    txt(ax, zero, ya - 1.6, "0", va="top")
    arrow(ax, (mids[1], ybk - 3.0), (zero + 0.62 * band, ya + 3.2), lw=0.5)
    arrow(ax, (mids[0], ybk - 3.0), (mids[0], ya + 2.6), lw=0.5)
    ax.add_patch(Polygon([(mids[0] - 1.1, ya + 2.3), (mids[0] + 1.1, ya + 2.3), (mids[0], ya + 0.25)], closed=True,
                         fc=S.C["satellite"], ec=EDGE["sat"], lw=0.4, zorder=8))
    txt(ax, 7.0, ya - 1.6, r"gain: $\Delta$ here and $p<0.05$", ha="left", va="top")
    txt(ax, zero + band + 2.4, ya + 2.7, "retraining\nnoise", ha="left", va="center", linespacing=1.0)

    # ---------------- key, in the column left of the host forecast
    kx, ky0, kd = 1.6, 61.0, 3.1
    ax.add_patch(Rectangle((kx, ky0 - 0.85), 1.7, 1.7, fc=S.C["gauge"], ec="#CFCFCF", lw=0.2, zorder=6))
    ax.add_patch(Rectangle((kx + 1.7, ky0 - 0.85), 1.7, 1.7, fc="white", ec="#CFCFCF", lw=0.2, zorder=6))
    txt(ax, kx + 4.4, ky0, "kept gauge cell", ha="left")
    box(ax, kx + 0.3, ky0 - kd - 0.9, 2.8, 1.8, "white", "#4A4A4A", lw=0.45, z=6)
    txt(ax, kx + 4.4, ky0 - kd, r"one seed, $\hat{\mathbf{y}}$", ha="left")
    seg(ax, [kx, kx + 3.4], [ky0 - 2 * kd] * 2, ls=DASH)
    txt(ax, kx + 4.4, ky0 - 2 * kd, "optional", ha="left")
    S.save(fig, "fig_design")


if __name__ == "__main__":
    main()
