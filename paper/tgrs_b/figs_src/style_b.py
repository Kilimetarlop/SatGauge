"""Figure identity of paper B (author review 2026-11-21: "两个论文的图太相似了，你做出差异化，而且我很讨厌哑铃图").

The mechanics come from paper A's style.py: Nature typography, Times New Roman subfigure captions below each subfigure,
black text, borders in the dark shade of their fill, saving. The colours, colour maps, and chart grammar below belong
to paper B alone.
  gauge networks  brown: a ramp from the full network (dark) to no gauges (white); gauge fields in a brown ramp
  satellites      navy, and satellite fields in a navy ramp
  reanalysis      teal
  forecast model  grey
  retraining      a light grey band and open grey marks
  climate         isohyet classes of the gauge analysis (Crameri davos, reversed), the basemap of the study area
  red             only marks (warning glyph, a cell outside its band), never a category
Grammar: tile matrices, dot histograms, unit counts, and bars from zero. No dumbbell form: no dot-line-dot row, no
dot with whiskers, no capped error bar.
Validated with validate_palette.js of the dataviz skill (light surface, all pairs): gauge #A3621F, satellite
#2E5A9C, reanalysis #14A08E pass the lightness band, the chroma floor, colour-vision separation (worst deutan
dE 13.2, tritan 16.2) and the normal-vision floor (dE 21.0), with contrast >= 3:1 on white.
"""
import os
import sys

HERE_B = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE_B, "..", "..", "tgrs", "figs_src"))

import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

import nature_style as N  # noqa: E402
import style as _A  # noqa: E402
from style import (COL1, COL2, GRID_NAMES, MM, ROOT, SMALL, TEXT, TITLE, VARS, dark, panel, ptitle, setup, subcap,  # noqa: E402,F401
                   subcap_row, subcap_text)

OUT = os.path.join(HERE_B, "..", "figs")
DATA = os.path.join(HERE_B, "..", "figs_data")
DATA_A = _A.DATA                                  # shared geodata: basemaps, HydroBASINS, catchments, Natural Earth
INK = N.INK

C = {"gauge": "#A3621F", "satellite": "#2E5A9C", "reanalysis": "#14A08E", "nwp": "#6B6B6B", "terrain": "#8F8172",
     "seed": "#7A7A7A", "mark": "#C0392B", "ink": INK}
LIGHT = {"gauge": "#F3E3CD", "satellite": "#DCE5F2", "reanalysis": "#D3EFEA", "nwp": "#ECECEC", "terrain": "#EEE9E2"}
NOISE = "#E3E3E3"                                 # retraining-noise band
NETS = ["Full", "1/4", "1/16", "1/64", "None"]
NET = ["#6B3E14", "#A3621F", "#CF9A5E", "#EBCFA9", "#FFFFFF"]      # full network (dark) to no gauges (white)

GAUGE_SEQ = LinearSegmentedColormap.from_list("b_gauge", ["#FFFFFF", "#F3E3CD", "#D9A867", "#A3621F", "#5E3510"])
SAT_SEQ = LinearSegmentedColormap.from_list("b_sat", ["#FFFFFF", "#D3DEEE", "#7D9BC9", "#2E5A9C", "#16305A"])
DIV = LinearSegmentedColormap.from_list("b_div", ["#16305A", "#2E5A9C", "#9DB4D8", "#F7F7F7", "#E2C29B", "#A3621F",
                                                  "#5E3510"])              # gain (navy) to loss (brown)

P_EDGES = [200, 400, 800, 1600]                    # isohyets (mm per year): the classes of the climate basemap


def p_colors():
    import cmcrameri.cm as cmc
    return [cmc.davos_r(t) for t in (0.05, 0.2, 0.36, 0.52, 0.68)]


P_CMAP = None


def p_cmap():
    return ListedColormap(p_colors())


GRIDS = ["djk", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
NAMES = dict(GRID_NAMES, djk="Danjiangkou basin")


def save(fig, name):
    N.save(fig, os.path.join(OUT, name))


def lattice(ax, x, y, w, h, step_, nr=4, nc=8, z=5, lw=0.45):
    """A gauge network on a piece of the grid: kept cells in the network's brown, one cell in step x step; the empty
    network has a dashed frame."""
    k = {1: 0, 2: 1, 4: 2, 8: 3}.get(step_, 4)
    cw, ch = w / nc, h / nr
    for i in range(nr):
        for j in range(nc):
            if step_ is None:
                on = False
            elif step_ == 1:
                on = True
            else:
                o = step_ // 2
                on = i % step_ == o % nr and j % step_ == o % nc
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((x + j * cw, y + (nr - 1 - i) * ch), cw, ch, fc=C["gauge"] if on else "white",
                                   ec="#CFCFCF", lw=0.2, zorder=z))
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=dark(C["gauge"]), lw=lw,
                           ls="-" if step_ else (0, (1.8, 1.0)), zorder=z + 1))
    return k


def ellipse_xy(x, y, n_std=1.0, n=120):
    """Outline of the covariance ellipse of points (x, y) at n_std standard deviations."""
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, n)
    circ = np.stack([np.cos(t), np.sin(t)])
    pts = vecs @ (n_std * np.sqrt(vals)[:, None] * circ)
    return np.mean(x) + pts[0], np.mean(y) + pts[1]
