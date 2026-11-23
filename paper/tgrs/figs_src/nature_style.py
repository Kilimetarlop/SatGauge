"""Nature-standard figure toolkit for hydrology and hydrometeorology papers (Hydro Skills).

Copy this file next to the figure scripts of a paper and `import nature_style as N`.

Sources (read 2026-11-16):
  Nature Research Figure Guide, "Preparing figures - our specifications" and "Building and exporting figure panels":
    sans-serif type (Arial or Helvetica), text 5-7 pt, panel labels 8 pt bold upright lowercase (a, b, c),
    editable text with TrueType 42 fonts (pdf.fonttype 42), RGB, accessible palette after Wong (2011, Nat. Methods
    8, 441), no red/green pairs, no rainbow scales, no coloured text (keys and keylines instead), axis lines and
    ticks with units in parentheses, no background gridlines, no drop shadows, patterns or decorative icons,
    widths 89 mm (single), 120-136 mm (one and a half), 183 mm (double), height at most 170 mm.
  Crameri, Shephard and Heron (2020), Nat. Commun. 11, 5444: perceptually uniform scientific colour maps.
IEEE journals print at 88.9 mm (column) and 181.9 mm (text width); the Nature sizes fit them.
"""
from __future__ import annotations

import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects as pe
from matplotlib.colors import LightSource, LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Circle

MM = 1 / 25.4
W1, W15, W2, HMAX = 89 * MM, 128 * MM, 183 * MM, 170 * MM      # Nature widths and maximum height (inches)
IEEE1, IEEE2 = 88.9 * MM, 181.9 * MM                           # IEEE column and text width (inches)

# Wong (2011) palette, as reprinted by the Nature figure guide
WONG = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
        "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
INK, INK2, INK3 = "#1A1A1A", "#4D4D4D", "#808080"               # text, secondary text, tertiary marks
RULE = "#BFBFBF"                                                # frames, separators, zero lines
SEA, LAND = "#E6EEF4", "#F2F0EB"                                # map background tones
RIVER, LAKE = "#3C7DB8", "#A9C9E3"

TEXT, SMALL, TITLE, LABEL = 8.1, 8.1, 8.1, 8.1                 # point sizes (Nature: 5-7 pt; labels 8 pt bold)


def setup(base: float = TEXT) -> None:
    """Nature typography and axes for every figure of the paper."""
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial", "mathtext.default": "it", "mathtext.fallback": "stixsans",
        "font.size": base, "axes.labelsize": base, "axes.titlesize": TITLE, "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL, "legend.fontsize": SMALL, "legend.title_fontsize": SMALL, "figure.titlesize": TITLE,
        "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.minor.size": 1.2, "ytick.minor.size": 1.2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 1.5, "axes.titlepad": 3.0,
        "lines.linewidth": 1.0, "lines.markersize": 3.0, "patch.linewidth": 0.5, "hatch.linewidth": 0.4,
        "axes.grid": False, "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3, "legend.columnspacing": 0.9,
        "axes.prop_cycle": mpl.cycler(color=[WONG[k] for k in ("blue", "orange", "green", "skyblue", "purple", "yellow")]),
        "image.interpolation": "nearest", "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def panel_label(ax, letter: str, title: str | None = None, x: float = 0.0, y: float = 1.0, dx: float = -4.0,
                dy: float = 3.0, fig=None) -> None:
    """Bold 8-pt lowercase panel letter at the top-left corner, optionally followed by a 7-pt title.

    dx, dy are offsets in points from the axes corner (x, y in axes fraction)."""
    from matplotlib.transforms import offset_copy
    fig = fig or ax.figure
    tr = offset_copy(ax.transAxes, fig=fig, x=dx, y=dy, units="points")
    t = ax.text(x, y, letter, transform=tr, fontsize=LABEL, fontweight="bold", ha="right" if dx < 0 else "left",
                va="bottom", color=INK)
    if title:
        tr2 = offset_copy(ax.transAxes, fig=fig, x=dx + 3.0 if dx < 0 else dx + 9.0, y=dy, units="points")
        ax.text(x, y, title, transform=tr2, fontsize=TITLE, ha="left", va="bottom", color=INK)
    return t


def halo(width: float = 1.6, color: str = "white"):
    """Path effect that lifts labels off maps and images."""
    return [pe.withStroke(linewidth=width, foreground=color)]


def despine(ax, left: bool = True, bottom: bool = True) -> None:
    for side, keep in (("left", left), ("bottom", bottom), ("top", False), ("right", False)):
        ax.spines[side].set_visible(keep)
    if not left:
        ax.tick_params(left=False, labelleft=False)
    if not bottom:
        ax.tick_params(bottom=False, labelbottom=False)


def ramp(hex_color: str, n: int, light: float = 0.82, dark: float = 0.25):
    """n shades of one hue from light to dark (for ordered members of one family)."""
    c = np.array(to_rgb(hex_color))
    out = []
    for t in np.linspace(0, 1, n):
        if t < 0.5:
            mix = light * (1 - 2 * t)
            out.append(tuple(c + (1 - c) * mix))
        else:
            mix = dark * (2 * t - 1)
            out.append(tuple(c * (1 - mix)))
    return out


def cmap(name: str):
    """Scientific colour map by name: Crameri (cmcrameri), cmocean, or matplotlib, in that order."""
    try:
        import cmcrameri.cm as cmc
        if hasattr(cmc, name):
            return getattr(cmc, name)
    except ImportError:
        pass
    try:
        import cmocean
        if name in cmocean.cm.cmap_d:
            return cmocean.cm.cmap_d[name]
    except ImportError:
        pass
    return plt.get_cmap(name)


def sequential(hex_color: str, name: str = "seq", white: str = "#FFFFFF", dark: float = 0.45):
    """White to hue to dark-hue ramp for a field measured by one modality (Nature: one hue family per sensor)."""
    c = np.array(to_rgb(hex_color))
    return LinearSegmentedColormap.from_list(name, [white, tuple(c), tuple(c * (1 - dark))])


# ----------------------------------------------------------------------------------------------- maps
def relief_rgb(z: np.ndarray, dx: float, dy: float, land_cmap=None, sea: str = SEA, vmin: float = 0.0,
               vmax: float = 5500.0, azdeg: float = 315.0, altdeg: float = 40.0, vert_exag: float = 0.06,
               blend: str = "soft", tint: float = 0.55) -> np.ndarray:
    """Hillshaded land relief with a pale hypsometric tint and a flat sea, as an RGB array.

    z in metres (north-up rows); dx, dy cell sizes in metres. The tint stays pale so overlays dominate."""
    land_cmap = land_cmap or LinearSegmentedColormap.from_list(
        "hyps", ["#F4F1EA", "#E9E3D3", "#D9CFB8", "#C9B99A", "#B9A78A", "#EDEBE8"], N=256)
    ls = LightSource(azdeg=azdeg, altdeg=altdeg)
    zl = np.where(z > 0, z, 0.0)
    rgb = ls.shade(zl, cmap=land_cmap, vmin=vmin, vmax=vmax, vert_exag=vert_exag, dx=dx, dy=dy, blend_mode=blend)[..., :3]
    base = land_cmap(np.clip((zl - vmin) / (vmax - vmin), 0, 1))[..., :3]
    rgb = tint * base + (1 - tint) * rgb if tint < 1 else rgb
    rgb[z <= 0] = to_rgb(sea)
    return np.clip(rgb, 0, 1)


def scale_bar(ax, length_km: float, x0: float, y0: float, height: float = 0.012, segments: int = 2,
              color: str = INK, fontsize: float = SMALL) -> None:
    """Alternating scale bar for a projected map in metres; x0, y0 in axes fraction (lower-left corner).

    The bar is true only near its own position on a conformal or equal-area projection; place it near the
    region of interest (map-element validity depends on the projection)."""
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    xm = x_lo + x0 * (x_hi - x_lo)
    ym = y_lo + y0 * (y_hi - y_lo)
    h = height * (y_hi - y_lo)
    seg = length_km * 1e3 / segments
    for i in range(segments):
        ax.add_patch(mpl.patches.Rectangle((xm + i * seg, ym), seg, h, facecolor=color if i % 2 == 0 else "white",
                                           edgecolor=color, linewidth=0.4, zorder=20))
    for i in range(segments + 1):
        lab = f"{int(round(i * length_km / segments))}" + (" km" if i == segments else "")
        ax.text(xm + i * seg, ym + h * 1.6, lab, ha="center", va="bottom", fontsize=fontsize, color=color, zorder=20,
                path_effects=halo(1.2))


def north_arrow(ax, x: float, y: float, size: float = 0.05, color: str = INK) -> None:
    """Small north arrow in axes fraction (only needed when north is not up)."""
    ax.annotate("N", xy=(x, y), xytext=(x, y - size), xycoords="axes fraction", ha="center", va="top",
                fontsize=SMALL, color=color, arrowprops=dict(arrowstyle="-|>", lw=0.6, color=color))


# ----------------------------------------------------------------------------------------- schematics
def box(ax, x, y, w, h, fc="white", ec=INK, lw=0.6, r=0.012, ls="-", z=2, alpha=1.0):
    """Rounded module box in data coordinates (lower-left x, y)."""
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fc, edgecolor=ec,
                       linewidth=lw, linestyle=ls, zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def cuboid(ax, x, y, w, h, d, fc, ec=INK, lw=0.5, ang=35.0, z=3, alpha=1.0, light=0.45, dark=0.9):
    """Oblique 3-D box for a tensor: front face w x h at (x, y), depth d drawn up-right at angle ang (degrees).

    Convention: front height ~ grid rows, front width ~ log(channels), depth ~ grid columns. The top face is lighter
    and the side face slightly darker than the front, so the solid reads as lit from the upper left."""
    ox, oy = d * np.cos(np.radians(ang)), d * np.sin(np.radians(ang))
    c = np.array(to_rgb(fc))
    faces = [
        ([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], c),
        ([(x, y + h), (x + w, y + h), (x + w + ox, y + h + oy), (x + ox, y + h + oy)], c + (1 - c) * light),
        ([(x + w, y), (x + w + ox, y + oy), (x + w + ox, y + h + oy), (x + w, y + h)], c * dark),
    ]
    for pts, col in faces:
        ax.add_patch(Polygon(pts, closed=True, facecolor=tuple(np.clip(col, 0, 1)), edgecolor=ec, linewidth=lw,
                             joinstyle="round", zorder=z, alpha=alpha))
    return (x + w / 2, y + h / 2), (x + w + ox, y + h + oy)


def neurons(ax, x, yc, n_show, gap, r, fc="white", ec=INK, lw=0.5, ellipsis=True, z=4):
    """A column of neurons centred at (x, yc); a vertical ellipsis replaces the middle when ellipsis is True."""
    ys = yc + (np.arange(n_show) - (n_show - 1) / 2) * gap
    pts = []
    for i, yy in enumerate(ys):
        if ellipsis and n_show >= 5 and i == n_show // 2:
            ax.text(x, yy, r"$\vdots$", ha="center", va="center", fontsize=TEXT, color=INK2, zorder=z)
            continue
        ax.add_patch(Circle((x, yy), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))
        pts.append((x, yy))
    return pts


def arrow(ax, p0, p1, color=INK, lw=0.7, head=4.0, rad=0.0, z=5, ls="-", shrink=0.0):
    """Arrow with a small solid head; rad bends it (connectionstyle arc3)."""
    a = FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={head * 0.11},head_width={head * 0.07}",
                        connectionstyle=f"arc3,rad={rad}", color=color, linewidth=lw, zorder=z, linestyle=ls,
                        shrinkA=shrink, shrinkB=shrink, mutation_scale=10)
    ax.add_patch(a)
    return a


def elbow(ax, pts, color=INK, lw=0.7, head=4.0, z=5):
    """Orthogonal connector through the given points, with an arrow head on the last segment."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw, zorder=z, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, head=head, z=z)


def thumb(ax, x, y, w, h, data, cmap_, vmin=None, vmax=None, frame=INK, lw=0.5, z=4, mask=None):
    """Image thumbnail of a field placed in data coordinates (north-up rows)."""
    arr = np.ma.masked_where(mask == 0, data) if mask is not None else data
    im = ax.imshow(arr, extent=(x, x + w, y, y + h), origin="upper", cmap=cmap_, vmin=vmin, vmax=vmax,
                   interpolation="nearest", zorder=z, aspect="auto")
    if frame:
        ax.add_patch(mpl.patches.Rectangle((x, y), w, h, facecolor="none", edgecolor=frame, linewidth=lw, zorder=z + 0.1))
    return im


def stack(ax, x, y, w, h, fields, cmaps, step=(0.010, 0.012), vlims=None, frame=INK, lw=0.4, z=4):
    """Stacked thumbnails (a tensor of maps); the last field is drawn in front."""
    n = len(fields)
    for i, f in enumerate(fields):
        k = n - 1 - i
        vl = vlims[i] if vlims else (None, None)
        thumb(ax, x + k * step[0], y + k * step[1], w, h, f, cmaps[i] if isinstance(cmaps, (list, tuple)) else cmaps,
              vl[0], vl[1], frame=frame, lw=lw, z=z + i * 0.2)


def save(fig, path_without_ext: str, png_dpi: int = 600) -> None:
    os.makedirs(os.path.dirname(path_without_ext) or ".", exist_ok=True)
    fig.savefig(path_without_ext + ".pdf")
    fig.savefig(path_without_ext + ".png", dpi=png_dpi)
    plt.close(fig)
    try:
        print("saved", path_without_ext + ".pdf")
    except UnicodeEncodeError:
        print("saved", (path_without_ext + ".pdf").encode("ascii", "replace").decode())
