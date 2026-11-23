"""Shared figure style for the TGRS manuscript, built on the Nature-standard toolkit (nature_style.py, Hydro Skills).

Nature sizes (5-7 pt) in Times New Roman (author review 2026-11-23), IEEE widths (88.9 mm column, 181.9 mm text),
and one colour registry for the whole paper.

Colour registry (Wong/Okabe-Ito based; the chromatic modality hues pass the colour-vision check of the dataviz
validator: worst adjacent CVD distance 11.4, normal-vision 18.7). Orange and sky blue sit below 3:1 contrast
on white, so marks in those colours carry dark edges or direct labels.
  modalities  gauge blue, reanalysis bluish green, forecast model orange, satellite sky blue, terrain grey-brown
  LSRF        near-black; reference lines and the proposed rows
  families    postprocessing = orange ramp (acts on the forecast model), single-stage fusion = slate ramp,
              stacked variants = greys, observation-only forecast = gauge blue
  red         only for marks (warning glyphs, highlighted cells), never for a category
"""
import os
import re

import matplotlib.axes as maxes
import matplotlib.figure as mfig
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy

import nature_style as N

MM = N.MM
COL1, COL2 = N.IEEE1, N.IEEE2               # 88.9 mm and 181.9 mm (Nature: 89 and 183 mm)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "figs")
DATA = os.path.join(os.path.dirname(HERE), "figs_data")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TEST4 = os.path.join(ROOT, "exp_record", "test4")

C = {
    "lsrf": "#1A1A1A",
    "gauge": "#0072B2", "persistence": "#0072B2", "teleconnection": "#74A9CF",
    "reanalysis": "#009E73", "nwp": "#E69F00", "satellite": "#56B4E9", "terrain": "#8C7B6B", "season": "#9E9E9E",
    "obs_only": "#0072B2", "upper": "#7F7F7F", "clim": "#BDBDBD",
    "mark": "#C0392B",
}
PP = {"BC": "#7A4A00", "QM": "#A86500", "AnEn": "#D98C00", "Model-only MOS": "#F0B341"}      # orange ramp, dark -> light
FUSION = {"Early": "#1F3A5F", "Middle": "#3B5B82", "Late": "#5E7FA6", "Gated": "#8AA6C6", "Cross-attention": "#B9CBE0"}
STACKED = {"Stacked MOS": "#4D4D4D", "Forecast blend": "#7A7A7A", "U-Net early": "#5E7FA6", "U-Net stack": "#A6A6A6"}

GRID_NAMES = {"hjbasin": "Danjiangkou basin", "hanjiang": "Hanjiang", "huaihe": "Huaihe", "huaiup": "Upper Huaihe",
              "xijiang": "Xijiang", "loess": "Loess Plateau", "minjiang": "Minjiang", "songhua": "Songhua"}
GRID_ORDER = ["hjbasin", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
VARS = ["Precipitation", "Temperature", "Wind speed"]
LEAD_GROUPS = ["d1", "d2-3", "d4-7", "d8-15"]
LEAD_LABELS = ["1", "2–3", "4–7", "8–15"]
TEXT, SMALL, TITLE = N.TEXT, N.SMALL, N.TITLE


OURS = ("LSRF", "LSRF forcing", "seq")             # the proposed method and its exact attribution


def bold_ours(texts):
    """Set the proposed method's name in bold wherever a figure names it: legend entries, tick labels, direct labels
    (author review 2026-11-21: "图表里，我们的方法，指标内的最优值加粗引导表示"; house rule M-18)."""
    texts = texts.get_texts() if hasattr(texts, "get_texts") else texts
    for t in texts:
        if t.get_text() in OURS:
            t.set_fontweight("bold")


def dark(c, f=0.55):
    """Dark shade of a fill colour, used for its border or marker edge (author review 2026-11-21: every border is the
    dark shade of its own fill; text stays black unless it must stand out or associate)."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c)
    return mc.to_hex((r * f, g * f, b * f))


_LETTER = re.compile(r"^\(([a-z])\)\s*(.*)$", re.S)
# Subfigure captions (author review 2026-11-21: "子图名称也是新罗马字体，并且放在子图的正下方"): "(a) Title" in Times New
# Roman at the size of the IEEE figure caption, centred directly below each subfigure; the captions of one row share
# a baseline. Every other text of the figure is Times New Roman as well (2026-11-23).
SUBCAP_FAMILY, SUBCAP_SIZE, SUBCAP_GAP_MM = "Times New Roman", 8.1, 1.0
# House rule H-22 (author review 2026-11-23: "图内的文本大小起码要和图注文本大小一致"): no text prints below the IEEE
# caption (7.97 pt). The PDFs are scaled by about 0.994 to the text width, so 8.1 pt is the drawing floor; a string with
# a sub- or superscript takes 8.7 pt, so that its script (70 percent) reaches the 6-pt script size of the caption.
MIN_TEXT, MIN_SCRIPT_TEXT = 8.1, 8.7
_ORIG = {}


def subcap(target, letter, title=None):
    """Register the caption '(letter) title' of a subfigure made of one axes or a list of axes; it is placed when the
    figure is saved, below the lowest ink of its row."""
    axs = list(target) if isinstance(target, (list, tuple)) else [target]
    fig = axs[0].figure
    fig.__dict__.setdefault("_subcaps", []).append((axs, letter, title))


def subcap_text(ax, x, y, letter, title=None, **kw):
    """A subfigure caption at a fixed place (data coordinates of `ax`), for figures drawn on one millimetre canvas."""
    s = f"({letter})" + (f" {title}" if title else "")
    return _ORIG.get("atext", maxes.Axes.text)(ax, x, y, s, ha=kw.pop("ha", "center"), va=kw.pop("va", "top"),
                                               fontfamily=SUBCAP_FAMILY, fontsize=SUBCAP_SIZE, color=N.INK, **kw)


def subcap_row(fig, items):
    """Register one row of captions; items = [(artists, letter, title)], where the axes and legends in `artists` make
    one subfigure. The captions of the row share one baseline below the lowest of all their artists."""
    fig.__dict__.setdefault("_subcap_rows", []).append(items)


def _extent(a, r, inv):
    bb = a.get_tightbbox(r) if isinstance(a, maxes.Axes) else a.get_window_extent(r)
    (x0, y0), (x1, _) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
    if isinstance(a, maxes.Axes):                                  # centre on the plot area, not on its labels
        p = a.get_position()
        x0, x1 = p.x0, p.x1
    return x0, x1, y0


def _place_subcaps(fig):
    caps = fig.__dict__.get("_subcaps") or []
    rows_explicit = fig.__dict__.get("_subcap_rows") or []
    if not (caps or rows_explicit) or fig.__dict__.get("_subcaps_done"):
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    gap = SUBCAP_GAP_MM * MM / fig.get_size_inches()[1]
    for items in rows_explicit:
        ext = [[_extent(a, r, inv) for a in arts] for arts, _, _ in items]
        yf = min(e[2] for row in ext for e in row) - gap
        for (arts, letter, title), row in zip(items, ext):
            xc = (min(e[0] for e in row) + max(e[1] for e in row)) / 2
            s = f"({letter})" + (f" {title}" if title else "")
            _ORIG["ftext"](fig, xc, yf, s, ha="center", va="top", fontfamily=SUBCAP_FAMILY, fontsize=SUBCAP_SIZE,
                           color=N.INK)
    rows = []                                                      # captions whose plot areas share a bottom edge
    for item in sorted(caps, key=lambda c: -min(a.get_position().y0 for a in c[0])):
        y0 = min(a.get_position().y0 for a in item[0])
        if rows and abs(rows[-1][0] - y0) * fig.get_size_inches()[1] < 0.3:   # unequal heights, one row
            rows[-1][1].append(item)
        else:
            rows.append((y0, [item]))
    gap = SUBCAP_GAP_MM * MM / fig.get_size_inches()[1]
    for _, items in rows:
        bottom = min(a.get_tightbbox(r).y0 for axs, _, _ in items for a in axs)
        yf = inv.transform((0, bottom))[1] - gap
        for axs, letter, title in items:
            pos = [a.get_position() for a in axs]
            xc = (min(p.x0 for p in pos) + max(p.x1 for p in pos)) / 2
            s = f"({letter})" + (f" {title}" if title else "")
            _ORIG["ftext"](fig, xc, yf, s, ha="center", va="top", fontfamily=SUBCAP_FAMILY, fontsize=SUBCAP_SIZE,
                           color=N.INK)
    fig._subcaps_done = True


def _cap(kw, top):
    v = kw.get("fontsize", kw.get("size"))
    if isinstance(v, (int, float)) and v > top:
        kw.pop("size", None)
        kw["fontsize"] = top


def _install_nature_rules():
    """Route every figure script through the Nature rules: '(a) Title' becomes a bold 8-pt letter with a 7-pt
    title, no text exceeds 7 pt (panel letters 8 pt), and background gridlines are not drawn."""
    if getattr(maxes.Axes, "_nature_rules", False):
        return
    orig_title, orig_text, orig_ftext = maxes.Axes.set_title, maxes.Axes.text, mfig.FigureBase.text
    orig_xl, orig_yl = maxes.Axes.set_xlabel, maxes.Axes.set_ylabel
    _ORIG.update(ftext=orig_ftext, atext=orig_text)

    def set_title(self, label, fontdict=None, loc=None, pad=None, *, y=None, **kw):
        _cap(kw, N.TITLE)
        m = _LETTER.match(str(label))
        if m:
            letter, rest = m.groups()
            subcap(self, letter, rest or None)                      # placed below the subfigure when saved
            return self.title
        return orig_title(self, label, fontdict=fontdict, loc=loc, pad=pad, y=y, **kw)

    def text(self, x, y, s, fontdict=None, **kw):
        _cap(kw, N.LABEL if kw.get("fontweight") == "bold" else N.TITLE)
        return orig_text(self, x, y, s, fontdict=fontdict, **kw)

    def ftext(self, x, y, s, fontdict=None, **kw):
        _cap(kw, N.LABEL if kw.get("fontweight") == "bold" else N.TITLE)
        m = _LETTER.match(str(s))
        if m:
            letter, rest = m.groups()
            va = kw.get("va", kw.get("verticalalignment", "baseline"))
            orig_ftext(self, x, y, letter, fontsize=N.LABEL, fontweight="bold", ha="left", va=va)
            tr = offset_copy(self.transSubfigure, fig=self.figure, x=7.5, y=0, units="points")
            return orig_ftext(self, x, y, rest, transform=tr, fontsize=N.TITLE, ha="left", va=va)
        return orig_ftext(self, x, y, s, fontdict=fontdict, **kw)

    def xl(self, xlabel, fontdict=None, labelpad=None, **kw):
        _cap(kw, N.TEXT)
        return orig_xl(self, xlabel, fontdict=fontdict, labelpad=labelpad, **kw)

    def yl(self, ylabel, fontdict=None, labelpad=None, **kw):
        _cap(kw, N.TEXT)
        return orig_yl(self, ylabel, fontdict=fontdict, labelpad=labelpad, **kw)

    maxes.Axes.set_title, maxes.Axes.text, mfig.FigureBase.text = set_title, text, ftext
    maxes.Axes.set_xlabel, maxes.Axes.set_ylabel = xl, yl
    maxes.Axes.grid = lambda self, *a, **k: None
    maxes.Axes._nature_rules = True


TIMES = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
         "mathtext.fontset": "stix", "mathtext.default": "it"}     # STIX: the Times-compatible math font


def raise_text(fig):
    """Lift every text of the figure to the floor of house rule H-22, whatever size the script asked for. Tick labels
    are made at draw time from the size stored on their axis, so that size is raised first."""
    import matplotlib.text as mtext
    for a in fig.axes:
        for name, axis in (("x", a.xaxis), ("y", a.yaxis)):
            for which, kw in (("major", axis._major_tick_kw), ("minor", axis._minor_tick_kw)):
                ls = kw.get("labelsize")
                if isinstance(ls, (int, float)) and ls < MIN_TEXT:
                    a.tick_params(axis=name, which=which, labelsize=MIN_TEXT)
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if s.strip():
            low = MIN_SCRIPT_TEXT if "$" in s and re.search(r"[_^]", s) else MIN_TEXT
            if t.get_fontsize() < low:
                t.set_fontsize(low)


def setup():
    """Nature layout and sizes, with every text of a figure in Times New Roman (author review 2026-11-23:
    "图片内的英文也使用新罗马字体"; it replaces the Arial of the Nature guide for both papers)."""
    import matplotlib as mpl
    N.setup()
    mpl.rcParams.update(TIMES)
    _install_nature_rules()
    if not getattr(N, "_subcap_hook", False):                     # every save places the registered captions first
        orig_save = N.save

        def save_with_subcaps(fig, path_without_ext, png_dpi=600):
            raise_text(fig)
            _place_subcaps(fig)
            raise_text(fig)                                       # captions with a script, placed just now
            return orig_save(fig, path_without_ext, png_dpi)

        N.save = save_with_subcaps
        N._subcap_hook = True


def ptitle(ax, letter, title=None, dx=-4.0, dy=3.0, x=0.0, y=1.0):
    """Subfigure caption '(letter) title' in Times New Roman below the subfigure (formerly a Nature panel letter)."""
    return subcap(ax, letter, title)


def panel(ax, s, x=-0.02, y=1.02):
    return subcap(ax, s.strip("()"), None)


def save(fig, name):
    N.save(fig, os.path.join(OUT, name))
