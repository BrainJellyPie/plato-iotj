"""Common style of the figures: colors, the Inter typeface, type sizes and small drawing helpers."""

import glob, os, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap as LSC, to_rgb, to_rgba
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch,
    Circle,
    Rectangle,
    Polygon,
    PathPatch,
    Ellipse,
    Wedge,
)
from matplotlib.path import Path

fm.fontManager.ttflist = [
    f for f in fm.fontManager.ttflist if f.name != 'Inter'
]  # use the TrueType copies shipped here (SIL Open Font License), which embed cleanly in PDF
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts', 'Inter-*.ttf'))):
    fm.fontManager.addfont(f)
W = 516 / 72.27  # \textwidth of the two-column journal page, inches; every figure is placed at this width
INK, NAVY, STEEL, SKY = '#1B2430', '#1F3A5F', '#4A759C', '#A9C1D6'
RED, ROSE, OCHRE, SAND = '#A3292B', '#D98E84', '#C68A2E', '#EAD6A8'
SAGE, MOSS, PLUM, SLATE, FOG, IVORY = '#7F9470', '#4F6B4A', '#6B4869', '#7B8794', '#D9DEE3', '#FAF7F0'
BLUES = LSC.from_list('b', ['#FBF9F3', '#DDE7EE', '#B5CBDB', '#7FA5C2', '#4B7CA5', '#2B557F'])
REDS = LSC.from_list('r', ['#FAF7F0', '#F1DDCB', '#E2AE97', '#C9695A', '#A3292B', '#5E1418'])
DIV = LSC.from_list('d', ['#1F3A5F', '#4A759C', '#A9C1D6', '#FAF7F0', '#E6B8A2', '#BF5A4B', '#7E1B1F'])
HEAT = LSC.from_list('h', ['#FAF7F0', '#F0DDB0', '#DDAE5C', '#BF6B3A', '#8E2C2B', '#3C1A33'])
YEAR = LSC.from_list('y', ['#1F3A5F', '#4A759C', '#8FA7A3', '#D9B66A', '#C9763A', '#A3292B', '#5A1A2B'])
mpl.rcParams.update(
    {
        'font.family': 'Inter',
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Inter',
        'mathtext.it': 'Inter:italic',
        'mathtext.bf': 'Inter:bold',
        'font.size': 8,
        'axes.titlesize': 8.6,
        'axes.titleweight': 'semibold',
        'axes.titlepad': 4,
        'axes.labelsize': 8,
        'axes.labelpad': 1.8,
        'xtick.labelsize': 7.7,
        'ytick.labelsize': 7.7,
        'xtick.major.size': 2.2,
        'ytick.major.size': 2.2,
        'xtick.major.pad': 1.8,
        'ytick.major.pad': 1.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'axes.linewidth': 0.7,
        'axes.edgecolor': INK,
        'axes.labelcolor': INK,
        'text.color': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
        'legend.fontsize': 7.7,
        'legend.handlelength': 1.4,
        'legend.handletextpad': 0.45,
        'legend.borderaxespad': 0.2,
        'legend.labelspacing': 0.25,
        'legend.columnspacing': 0.9,
        'figure.facecolor': 'white',
        'savefig.dpi': 600,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.unicode_minus': True,
        'hatch.linewidth': 0.5,
        'lines.solid_capstyle': 'round',
    }
)
OURS = 'PLATO'


def lab(ax, s, title=None, dx=0, dy=0, fig=None):
    """Panel letter and title on one line above the axes, outside the plot area."""
    f = ax.figure
    p = ax.get_position()
    w, h = f.get_size_inches()
    x = p.x0 + dx / w
    y = p.y1 + (4.2 / 72 + dy) / h
    f.text(x, y, f'({s})', fontsize=9, fontweight='bold', ha='left', va='baseline', color=INK)
    if title:
        f.text(
            x + 0.225 / w, y, title, fontsize=8.6, fontweight='medium', ha='left', va='baseline', color=INK
        )


def box(fig, x, y, w, h):
    """Axes placed in inches from the lower left corner."""
    W_, H_ = fig.get_size_inches()
    return fig.add_axes([x / W_, y / H_, w / W_, h / H_])


def glow(ax, x, y, c, lw=1.6, z=5, **k):
    for w, a in ((lw * 3.6, 0.10), (lw * 2.2, 0.16)):
        ax.plot(x, y, color=c, lw=w, alpha=a, zorder=z - 1)
    return ax.plot(x, y, color=c, lw=lw, zorder=z, **k)[0]


def lighten(c, a):
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * a)


def hbar(ax, y, w, c, h=0.7, x0=0, z=3, c0=None):
    """Horizontal bar with a soft gradient."""
    if w - x0 == 0:
        return
    cm = LSC.from_list('g', [c0 or lighten(c, 0.72), c])
    ax.imshow(
        np.linspace(0, 1, 128)[None],
        extent=(x0, w, y - h / 2, y + h / 2),
        aspect='auto',
        cmap=cm,
        zorder=z,
        interpolation='bilinear',
    )
    ax.add_patch(Rectangle((x0, y - h / 2), w - x0, h, fill=False, ec=c, lw=0.5, zorder=z + 1))


def vbar(ax, x, h, c, w=0.7, y0=0, z=3):
    cm = LSC.from_list('g', [lighten(c, 0.72), c])
    ax.imshow(
        np.linspace(0, 1, 128)[:, None],
        extent=(x - w / 2, x + w / 2, y0, h),
        aspect='auto',
        cmap=cm,
        origin='lower',
        zorder=z,
        interpolation='bilinear',
    )
    ax.add_patch(Rectangle((x - w / 2, y0), w, h - y0, fill=False, ec=c, lw=0.5, zorder=z + 1))


def under(ax, x, y, c, y0=None, a=0.45, z=1):
    """Gradient fill between a curve and its floor."""
    lo = ax.get_ylim()[0] if y0 is None else y0
    hi = np.nanmax(y)
    g = np.zeros((100, 1, 4))
    g[..., :3] = to_rgb(c)
    g[..., 3] = np.linspace(0, a, 100)[:, None]
    im = ax.imshow(g, extent=(np.nanmin(x), np.nanmax(x), lo, hi), aspect='auto', origin='lower', zorder=z)
    v = np.r_[np.c_[x, y], [[x[-1], lo], [x[0], lo]]]
    p = Polygon(v, fc='none', ec='none')
    ax.add_patch(p)
    im.set_clip_path(p)
    return im


def halo(t, w=1.6, c='white'):
    t.set_path_effects([pe.withStroke(linewidth=w, foreground=c)])
    return t


def cbar(fig, im, rect, label=None, ticks=None, orientation='horizontal', labels=None, size=7.5):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation=orientation, ticks=ticks)
    cb.outline.set_linewidth(0.4)
    cax.tick_params(length=1.6, pad=1.2, width=0.5, labelsize=size)
    if labels:
        cb.set_ticklabels(labels)
    if label:
        cb.set_label(label, fontsize=size, labelpad=1)
    return cb


def save(fig, name):
    """Vector figure in the folder figures next to the code."""
    w, h = fig.get_size_inches()
    d = os.environ.get(
        'PLATO_FIGURES', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
    )
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + '.pdf'), dpi=600)
    print(name, f'{w * 25.4:.1f} x {h * 25.4:.1f} mm')
    plt.close(fig)
