"""Fig. 3: drift and a real change of the environment that follow the same curve, and the drift of single sensors."""

from figstyle import *
from figdata import *
from matplotlib.lines import Line2D

H = 2.02
fig = plt.figure(figsize=(W, H))
E = Z('change_example')
n = len(E['drift|curve'])
t = 2009.67 + (np.arange(n) + 0.5) / 36.525
b, h = 0.37, 1.27
# (a,b) one curve, added once as drift and once as a real change
for q, (case, tt) in enumerate((('drift', 'Added as drift'), ('change', 'Added as real change'))):
    ax = box(fig, 0.40 + q * 1.70, b, 1.40, h)
    T_ = E[case + '|curve']
    ax.axvspan(t[0], t[0] + 1, color=SAND, alpha=0.45, lw=0, zorder=0)
    ax.axhline(0, color=INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.plot(t, T_, color=INK, lw=2.2, zorder=3)
    ax.plot(t, E[case + '|iTransformer'], color=OCHRE, lw=1.1, zorder=4)
    ax.plot(t, E[case + '|PLATO'], color=RED, lw=1.4, zorder=5)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-2.05, 0.85)
    ax.set_yticks([-2, -1, 0])
    ax.set_xticks([2010, 2013, 2016])
    if q == 0:
        ax.set_ylabel('Temperature (°C)', labelpad=1)
        halo(ax.text(2010.1, -1.62, 'drift, to be removed', fontsize=7.5, va='center'), 1.4)
    else:
        ax.set_yticklabels([])
        halo(ax.text(2010.1, -1.62, 'change, to be kept', fontsize=7.5, va='center'), 1.4)
    lab(ax, 'ab'[q], tt, dx=-0.02)
# (c) share of both that a method removes
ax = box(fig, 3.98, b, 1.38, h)
MK = dict(samoylov='o', bayelva='s', arho='D', freiburg='^', safe='v')
lo, hi = -22, 128
ax.plot([lo, hi], [lo, hi], color=SLATE, lw=0.8, ls=(0, (3, 2)), zorder=1)
f = lambda k, m, c: 100 * np.mean(
    [r[c][m][0] for r in J('change_' + k)['rows']['1.5' if k in ('samoylov', 'bayelva') else '8.0']]
)
far = 0
for k in NETS:
    for m in RELATIVE + LEARNED:
        x, y = f(k, m, 'change'), f(k, m, 'drift')
        far += not (lo < x < hi and lo < y < hi)
        ax.scatter(
            np.clip(x, lo + 3, hi - 3),
            np.clip(y, lo + 3, hi - 3),
            s=13,
            marker=MK[k],
            color=lighten(STEEL if m in RELATIVE else OCHRE, 0.15),
            ec='white',
            lw=0.4,
            zorder=4,
            alpha=0.92,
        )
    rv = min(
        VERSIONS,
        key=lambda n_: np.mean(
            [
                r['drift']['T+M|' + n_][1]
                for r in J('change_' + k)['rows']['1.5' if k in ('samoylov', 'bayelva') else '8.0']
            ]
        ),
    )
    ax.scatter(
        f(k, 'T+M|' + rv, 'change'),
        f(k, 'T+M|' + rv, 'drift'),
        s=17,
        marker=MK[k],
        color=SAGE,
        ec='white',
        lw=0.4,
        zorder=5,
    )
    ax.scatter(
        f(k, 'PLATO', 'change'),
        f(k, 'PLATO', 'drift'),
        s=26,
        marker=MK[k],
        color=RED,
        ec='white',
        lw=0.5,
        zorder=6,
    )
    print(k, 'PLATO', round(f(k, 'PLATO', 'drift')), round(f(k, 'PLATO', 'change')))
print('points outside the frame', far)
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xticks([0, 50, 100])
ax.set_yticks([0, 50, 100])
ax.set_xlabel('Real change removed (%)')
ax.set_ylabel('Drift removed (%)', labelpad=0)
lab(ax, 'c', 'Drift or change', dx=-0.02)
halo(ax.text(14, 112, 'PLATO', color=RED, fontsize=7.7, ha='left', va='center'), 1.4)
halo(ax.text(12, 58, 'T+M', color=MOSS, fontsize=7.7, ha='left', va='center'), 1.4)
ax.text(76, 58, 'no reference', color='#5E6A77', fontsize=7.4, rotation=45 * 0.9, ha='center', va='center')
# (d) single sensors that drift by themselves
ax = box(fig, 5.86, b, 1.24, h)
x = np.arange(5)
for i, k in enumerate(NETS):
    R = J('single_' + k)
    g = lambda m: np.mean([r[m][0] for r in R]) / np.mean([r['No correction'][0] for r in R]) * 100
    bb = min(versions(R[0]), key=g)
    vbar(ax, i - 0.21, g(bb), STEEL, 0.36)
    vbar(ax, i + 0.21, g('PLATO'), RED, 0.36)
    print(k, bb, round(g(bb)), 'PLATO', round(g('PLATO')))
ax.axhline(100, color=INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
ax.set_xlim(-0.6, 4.6)
ax.set_ylim(0, 112)
ax.set_yticks([0, 50, 100])
ax.set_xticks(x, [SHORT[k] for k in NETS])
ax.tick_params(axis='x', length=0, labelsize=7.3)
ax.set_ylabel('Remaining error (%)', labelpad=0)
lab(ax, 'd', 'Few sensors drift', dx=-0.16)
hs = [
    Line2D([], [], color=INK, lw=2.2, label='added curve'),
    Line2D([], [], color=RED, lw=1.4, label='PLATO'),
    Line2D([], [], color=OCHRE, lw=1.1, label='iTransformer'),
    Line2D([], [], color=STEEL, lw=0, marker='o', ms=4, mec='white', mew=0.4, label='relative'),
    Line2D([], [], color=OCHRE, lw=0, marker='o', ms=4, mec='white', mew=0.4, label='learned'),
] + [
    Line2D([], [], color=SLATE, lw=0, marker=MK[k], ms=3.8, mec='white', mew=0.3, label=SHORT[k])
    for k in NETS
]
fig.legend(
    handles=hs,
    loc='upper center',
    bbox_to_anchor=(0.5, 1.002),
    ncol=10,
    columnspacing=0.95,
    handlelength=1.15,
    handletextpad=0.3,
    borderpad=0,
    borderaxespad=0,
    fontsize=7.4,
)
save(fig, 'fig_change')
