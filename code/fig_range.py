"""Fig. 6: operating range in three networks, in percent of the error without correction."""

from figstyle import *
from figdata import *
from matplotlib.lines import Line2D

K = ['samoylov', 'bayelva', 'arho']
D = {k: J('sweep_' + k) for k in K}
CK = dict(samoylov=NAVY, bayelva=STEEL, arho=PLUM)
MK = dict(samoylov='o', bayelva='s', arho='D')
MS = dict(samoylov=4.9, bayelva=3.8, arho=2.9)
H = 1.62
fig = plt.figure(figsize=(W, H))
BL = (0, (1, 1.2))


def ref(k, part):
    """Error without correction under the same condition."""
    return 100 / np.array([np.mean([q['No correction'] for q in ys]) for ys in D[k][part]['y']])


def get(k, part, m):
    v = [[q[m] for q in ys] for ys in D[k][part]['y']]
    return np.array([np.mean(q) for q in v]) * ref(k, part), np.array([np.std(q) for q in v]) * ref(k, part)


P = [
    ('share', 'Shared part of the drift', 'pct', 'Share of variance (%)'),
    ('anchors', 'Sensors at a fixed point', 'log', 'Number of sensors'),
    ('rare', 'Rare fixed points', 'lin', 'Years between fixed points'),
]
cw, gx, x0, b, h = 1.395, 0.375, 0.37, 0.345, 0.93
for i, (p, tt, sc, xl) in enumerate(P):
    ax = box(fig, x0 + i * (cw + gx), b, cw, h)
    hi = 0
    for k in K:
        x = np.array(D[k][p]['x'], float)
        m, s = get(k, p, 'PLATO')
        X = x * 100 if sc == 'pct' else x
        ax.fill_between(X, m - s, m + s, color=lighten(CK[k], 0.68), lw=0, alpha=0.7, zorder=2)
        ax.plot(
            X,
            m,
            color=CK[k],
            lw=1.4,
            marker=MK[k],
            ms=MS[k],
            mfc=CK[k],
            mec='white',
            mew=0.45,
            zorder=6 + K.index(k) / 10,
        )
        hi = max(hi, (m + s).max())
        if p == 'share':
            a = np.array([blind(o)[0] for o in D[k][p]['y']]) * ref(k, p)
            print(k, 'PLATO', np.round(m), 'best blind', np.round(a))
            ax.plot(X, a, color=CK[k], lw=1.1, ls=BL, zorder=4)
            hi = max(hi, a.max())
    if p == 'share':
        ax.axvline(95, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    if sc == 'log':
        ax.set_xscale('log')
        ax.set_xticks([1, 2, 4, 8, 16, 32], ['1', '2', '4', '8', '16', '32'])
        ax.minorticks_off()
    if p == 'rare':
        ax.set_xticks([1, 2, 3, 4])
    ax.set_ylim(0, hi * 1.08)
    ax.locator_params(axis='y', nbins=4)
    ax.grid(axis='y', color=FOG, lw=0.4)
    ax.set_axisbelow(True)
    ax.set_xlabel(xl)
    lab(ax, 'abc'[i], tt, dx=-0.02)
    if i == 0:
        ax.set_ylabel('Remaining error (%)')
# (d) direction of the drift in air
ax = box(fig, x0 + 3 * (cw + gx), b, cw, h)
A3 = ['arho', 'freiburg', 'safe']
xs = 0
tk = []
for sg, lb in ((False, 'falling'), (True, 'rising')):
    for k in A3:
        R_ = [r for r in comparison(k)['rows'] if (r['sign'] > 0) == sg]
        f = lambda m: np.mean([r[m]['all'] for r in R_])
        n0 = f('No correction') / 100
        bb = min(f(m) for m in versions(R_[0])) / n0
        vbar(ax, xs - 0.2, bb, OCHRE, 0.36)
        vbar(ax, xs + 0.2, f('PLATO') / n0, RED, 0.36)
        print(lb, k, 'blind', round(bb), 'PLATO', round(f('PLATO') / n0))
        tk.append((xs, SHORT[k]))
        xs += 1
    xs += 0.25
ax.set_xlim(-0.6, xs - 0.65)
ax.set_ylim(0, 128)
ax.set_yticks([0, 50, 100])
ax.set_xticks([t for t, _ in tk], [l_ for _, l_ in tk])
ax.tick_params(axis='x', length=0, labelsize=7.0)
ax.text(1, 117, 'falling', ha='center', va='center', fontsize=7.6)
ax.text(4.25, 117, 'rising', ha='center', va='center', fontsize=7.6)
ax.set_xlabel('Direction of the reading')
lab(ax, 'd', 'Drift direction in air', dx=-0.02)
h_ = [
    Line2D([], [], color=CK[k], lw=1.4, marker=MK[k], ms=3.8, mec='white', mew=0.4, label=NAME[k]) for k in K
] + [
    Line2D([], [], color=INK, lw=1.4, label=OURS),
    Line2D([], [], color=INK, lw=1.1, ls=BL, label='best blind method'),
    Rectangle((0, 0), 1, 1, fc=lighten(RED, 0.3), ec='none', label='PLATO (d)'),
    Rectangle((0, 0), 1, 1, fc=lighten(OCHRE, 0.3), ec='none', label='best blind (d)'),
]
fig.legend(
    handles=h_,
    loc='center',
    bbox_to_anchor=(0.5, 1 - 0.075 / H),
    ncol=7,
    columnspacing=1.0,
    handlelength=1.5,
    handletextpad=0.35,
    borderpad=0,
)
save(fig, 'fig_range')
