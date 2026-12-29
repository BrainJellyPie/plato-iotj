"""Fig. 7: real drift, a shift shared by most sensors, two kinds of drift, and the marks of the station engineers."""

from figstyle import *
from figdata import *
import pandas as pd

B = Z('bayelva_estimates')
H = 2.62
fig = plt.figure(figsize=(W, H))
S, FB = B['S'], B['flag']
nb, N = S.shape
e0 = int(B['e0'])
t = 1998.70 + (np.arange(nb) + 0.5) / 36.525
nm = [f"{int(d)} cm" for d in B['depth']]
bot, tall = 0.355, 2.095
# (a) shared shift at Samoylov, thermometers whose own plateaus are withheld
T1, h = 1.665, 0.785
ax = box(fig, 0.53, T1, 1.87, h)
R = J('samoylov')['rows']
yy = np.arange(2003, 2019)
for key, c, l_, ls, mk_ in (
    ('No correction', SLATE, 'before', (0, (3, 1.4)), 'o'),
    ('T+M|third', SAGE, 'T+M', (0, (5, 1.2)), 's'),
    ('PLATO', RED, 'PLATO', '-', 'D'),
):
    v = np.array([r[key]['by'] for r in R])
    m = v.mean(0)
    if key != 'T+M|third':
        lo, hi = np.quantile(v, [0.1, 0.9], axis=0)
        ax.fill_between(yy, lo, hi, color=lighten(c, 0.75), lw=0, zorder=2, alpha=0.8)
    ax.plot(
        yy,
        m,
        color=c,
        lw=1.4 if key == 'PLATO' else 1.2,
        ls=ls,
        marker=mk_,
        ms=3.4,
        mec='white',
        mew=0.4,
        zorder=5 + (key == 'PLATO'),
        label=l_,
    )
    print(key, np.round(m, 3))
ax.axhline(0, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
ax.set_xlim(2002.6, 2018.5)
ax.set_ylim(-0.21, 0.34)
ax.set_yticks([-0.2, 0, 0.2], ['−0.2', '0', '0.2'])
ax.set_ylabel('Change (°C)', labelpad=1)
ax.set_xticks([2005, 2010, 2015])
ax.legend(
    loc='upper center', ncol=3, handlelength=1.5, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.0
)
lab(ax, 'a', 'Shared shift, withheld sensors', dx=-0.50)
# (b) shared shift and single failures: a comparison among sensors against a fixed point
ax = box(fig, 0.53, bot, 1.87, 0.74)
Q = J('american_river')['excluded 20-95']
g = (
    lambda n: 100
    * np.mean([abs(r[n]['median']) for r in R])
    / np.mean([abs(r['No correction']['median']) for r in R])
)
v = [
    (g('Consensus'), g('PLATO')),
    (100 * Q['Consensus'] / Q['No correction'], 100 * Q['PLATO'] / Q['No correction']),
]
print('remaining offset', np.round(v, 1))
for x, (a, b) in enumerate(v):
    vbar(ax, x - 0.19, a, STEEL, 0.34)
    vbar(ax, x + 0.19, b, RED, 0.34)
ax.axhline(100, color=INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
ax.set_xlim(-0.55, 1.55)
ax.set_ylim(0, 168)
ax.set_yticks([0, 50, 100, 150])
ax.set_xticks([0, 1], ['median shift\n(Samoylov)', 'single offsets\n(American R.)'])
ax.tick_params(axis='x', length=0)
ax.set_ylabel('Remaining\noffset (%)', labelpad=1, linespacing=1.0)
ax.text(0.62, 152, 'consensus', color=STEEL, fontsize=7.6, ha='right', va='center')
ax.text(1.12, 152, 'PLATO', color=RED, fontsize=7.6, va='center')
lab(ax, 'b', 'Two kinds of drift', dx=-0.50)
# (c) estimated drift, the data that the engineers marked are outlined
ax = box(fig, 2.98, bot, 2.02, tall)
o = np.argsort(np.where(FB.any(0), 100, 0) + np.nanmean(np.abs(S[-60:]), 0))
mk = [r for r, j in enumerate(o) if FB[:, j].any()]
hh = np.where(np.isin(np.arange(N), mk), 1.72, (N - 1.72 * len(mk)) / (N - len(mk)))
ed = np.r_[0, np.cumsum(hh)]
mid = (ed[1:] + ed[:-1]) / 2
im = ax.pcolormesh(
    np.linspace(t[0], t[-1], nb + 1), ed, S[:, o].T, cmap=DIV, vmin=-1.5, vmax=1.5, rasterized=True
)
ax.set_facecolor(IVORY)
ax.set_ylim(0, N)
for r, j in enumerate(o):
    f = FB[:, j]
    f = (
        pd.Series(f.astype(float))
        .rolling(9, center=True, min_periods=1)
        .max()
        .rolling(9, center=True, min_periods=1)
        .min()
        .values
        > 0.5
    )
    e = np.where(np.diff(np.r_[0, f.astype(int), 0]))[0]
    for a, b in zip(e[::2], e[1::2]):
        if b - a > 6:
            ax.add_patch(
                Rectangle(
                    (t[a], ed[r] + 0.10),
                    t[min(b, nb) - 1] - t[a],
                    hh[r] - 0.20,
                    fill=False,
                    ec=INK,
                    lw=0.95,
                    zorder=6,
                    joinstyle='round',
                )
            )
rest = [r for r in range(N) if r not in mk][1::3]
ax.axvspan(t[0], t[e0], color=SAND, alpha=0.5, lw=0)
ax.set_yticks(mid[rest + mk], [nm[o[r]] for r in rest + mk], fontsize=7.4)
ax.set_xticks([2000, 2003, 2006, 2009])
ax.tick_params(axis='y', length=0)
lab(ax, 'c', 'Drift found by ' + OURS, dx=-0.43)
cbar(fig, im, [2.98 / W, 0.070 / H, 0.36 / W, 0.062 / H], ticks=[])
fig.text(2.95 / W, 0.101 / H, '≤ −1.5', fontsize=7.7, ha='right', va='center')
fig.text(3.37 / W, 0.101 / H, '≥ 1.5 °C', fontsize=7.7, va='center')
ax.figure.add_artist(
    Rectangle(
        (3.88 / W, 0.065 / H), 0.16 / W, 0.075 / H, transform=fig.transFigure, fill=False, ec=INK, lw=0.95
    )
)
fig.text(4.08 / W, 0.101 / H, 'engineers’ mark', fontsize=7.7, va='center')
# (d) offset to unmarked neighbors in seasons without a fixed point
ax = box(fig, 5.60, bot, 1.48, tall)
fl = FB.any(0)
J_ = np.where(fl)[0]
bf, af = [], []
for j in J_:
    q = np.isfinite(B['ref'][:, j]) & (np.arange(nb) >= np.where(FB[:, j])[0][0])
    bf.append(np.median(B['ref'][q, j]))
    af.append(np.median((B['ref'] - B['est'])[q, j]))
oo = np.argsort(np.abs(bf))
for r, i in enumerate(oo):
    ax.plot([bf[i], af[i]], [r, r], color=lighten(RED, 0.60), lw=2.4, zorder=2, solid_capstyle='round')
    ax.scatter(bf[i], r, s=24, color=SLATE, ec='white', lw=0.5, zorder=5, label='before' if r == 0 else None)
    ax.scatter(
        af[i], r, s=26, marker='D', color=RED, ec='white', lw=0.5, zorder=6, label='after' if r == 0 else None
    )
ax.axvline(0, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
ax.set_yticks(range(len(oo)), [nm[J_[i]] for i in oo])
ax.set_ylim(-0.7, len(oo) - 0.3)
ax.set_xlim(-1.2, 5.4)
ax.set_xticks([0, 2, 4])
ax.tick_params(axis='y', length=0)
ax.set_xlabel('Offset from neighbors (°C)')
ax.legend(loc='lower right', handletextpad=0.1, handlelength=1.2, borderaxespad=0.1)
lab(ax, 'd', 'Marked sensors', dx=-0.43)
save(fig, 'fig_real')
