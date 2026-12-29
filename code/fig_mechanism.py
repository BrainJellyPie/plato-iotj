"""Fig. 5: plateaus after the sensors have drifted, the mean drift over time, and the contribution of the parts of PLATO."""

from figstyle import *
from figdata import *
from matplotlib.lines import Line2D

S, A = Z('main_samoylov_example'), Z('main_arho_example')
H = 2.62
fig = plt.figure(figsize=(W, H))
tm = lambda n, t0: t0 + (np.arange(n) + 0.5) / 36.525
top, h1 = 2.455, 0.84
b1 = top - h1


def strip(x, y, w, im, lo, hi):
    cbar(fig, im, [x / W, (y - 0.032) / H, w / W, 0.062 / H], ticks=[])
    fig.text((x - 0.03) / W, y / H, lo, fontsize=7.6, ha='right', va='center')
    fig.text((x + w + 0.03) / W, y / H, hi, fontsize=7.6, ha='left', va='center')


# (a) stationary periods of all thermometers, relative to each sensor's own plateau level
ax = box(fig, 0.37, b1, 2.72, h1)
L, w, ok, be = S['L'], S['w'], S['ok'], S['beta']
t = 2010.67 + (np.arange(len(L)) + 0.5) / 365.25
r = np.random.default_rng(0)
I, J_ = np.where(ok & (np.abs(L - be) < 3.2))
q = r.permutation(len(I))
I, J_ = I[q], J_[q]
v = w[I, J_]
o = np.argsort(v)
sc = ax.scatter(
    t[I][o],
    (L[I, J_] - be[J_])[o],
    c=v[o],
    cmap=LSC.from_list('w', ['#C3CFDA', '#A9C1D6', '#D9A07A', RED]),
    s=1.6,
    lw=0,
    rasterized=True,
    zorder=2,
    vmin=0,
    vmax=1,
)
x = tm(len(S['B']), 2010.67)
ax.plot(x, S['B'].mean(1), color=INK, lw=1.2, zorder=5)
ax.set_xlim(x[0], x[-1])
ax.set_ylim(-3, 2.6)
ax.set_ylabel('Level (°C)')
ax.axvspan(x[0], x[0] + 1, color=SAND, alpha=0.45, lw=0, zorder=0)
ax.set_xticks(range(2011, 2020, 2))
lab(ax, 'a', 'Stationary periods in soil', dx=-0.02)
halo(ax.text(2013.42, 1.72, 'mean true drift', fontsize=7.7, zorder=9), 1.6)
ax.annotate('', (2013.0, 0.05), (2013.5, 1.6), arrowprops=dict(arrowstyle='-', lw=0.6, color=INK), zorder=8)
strip(2.68, top + 0.10, 0.30, sc, 'weight  0', '1')
# (b,c) shared drift: truth, estimate, best alternatives
for ax, D, t0, nm, c_, un, tk in (
    (box(fig, 3.56, b1, 1.50, h1), S, 2010.67, 'Mean drift, soil', 'b', '°C', [2012, 2015, 2018]),
    (
        box(fig, 5.55, b1, 1.55, h1),
        A,
        2013.75,
        'Mean drift, air',
        'c',
        '% RH',
        [2014, 2015, 2016, 2017],
    ),
):
    x_ = tm(len(D['B']), t0)
    for n, c, l_, ls in (
        ('PRNet (shrunk)', PLUM, 'PRNet', (0, (4, 1.2))),
        ('iTransformer (shrunk)', OCHRE, 'iTransformer', '-'),
        ('Consensus (shrunk)', STEEL, 'consensus', (0, (1, 1.1))),
    ):
        ax.plot(x_, D[n].mean(1), color=c, lw=1.1, ls=ls, zorder=4.5 if l_ == 'consensus' else 4, label=l_)
    ax.plot(x_, D['B'].mean(1), color=INK, lw=2, zorder=5, label='true drift')
    ax.plot(x_, D['PLATO'].mean(1), color=RED, lw=1.1, zorder=6, label=OURS)
    ax.set_xlim(x_[0], x_[-1])
    ax.set_ylabel(f'Drift ({un})')
    ax.set_xticks(tk)
    lab(ax, c_, nm, dx=-0.02)
hd, lb = ax.get_legend_handles_labels()
fig.legend(
    hd,
    lb,
    loc='center right',
    bbox_to_anchor=(0.997, (b1 - 0.214) / H),
    ncol=5,
    columnspacing=0.9,
    handlelength=1.4,
    handletextpad=0.35,
    borderpad=0,
    borderaxespad=0,
)
# (d) change of the error when one part is removed
B1, h = 0.355, 0.80
Vv = [
    ('no shared drift', 'Shared drift'),
    ('no classifier', 'Classifier'),
    ('no plausibility check', 'Plausibility check'),
    ('no backward pass', 'Backward pass'),
    ('fixed rates and levels', 'Learned rates, levels'),
    ('no common-shift step', 'Common-shift step'),
]
Fv = {k: J('components_' + k)['rows'] for k in NETS}
val = lambda k, n: np.mean(Fv[k][f'standard|{n}'])
col = lambda d: DIV(0.5 + 0.5 * np.sign(d) * min(1, (abs(d) / 1.5) ** 0.5))
siz = lambda d: 7 + 66 * min(1, abs(d) / 1.5) ** 0.6
ax = box(fig, 1.24, B1 - 0.02, 1.62, h)
nv = len(Vv)
for i in range(nv):
    ax.plot([-0.45, 4.45], [i, i], color='white', lw=0.8, zorder=1)
for x, k in enumerate(NETS):
    f = val(k, 'full')
    for i, (v, _) in enumerate(Vv):
        d = val(k, v) / f - 1
        ax.scatter(
            x, nv - 1 - i, s=siz(d), color=col(d), ec=lighten(INK, 0.3), lw=0.4, zorder=4, clip_on=False
        )
ax.add_patch(
    FancyBboxPatch(
        (-0.5, -0.5),
        5.0,
        nv - 0.02,
        boxstyle='round,pad=0,rounding_size=.25',
        fc=lighten(SAND, 0.62),
        ec='none',
        zorder=0,
    )
)
ax.set_xlim(-0.52, 4.52)
ax.set_ylim(-0.52, nv - 0.46)
ax.set_yticks(range(nv), [l_ for _, l_ in Vv][::-1])
ax.set_xticks(range(5), [SHORT[k] for k in NETS])
ax.tick_params(length=0, pad=2)
[q.set_visible(False) for q in ax.spines.values()]
fig.text(0.355 / W, (B1 + h + 0.058) / H, '(d)', fontsize=9, fontweight='bold')
fig.text(0.58 / W, (B1 + h + 0.058) / H, 'Removing one part', fontsize=8.6, fontweight='medium')
lx = box(fig, 1.12, 0.035, 1.80, 0.12)
lx.axis('off')
lx.set_xlim(0, 180)
lx.set_ylim(0, 1)
lx.text(-4, 0.46, 'change of error (%)', fontsize=7.6, va='center', ha='right')
for d, t_, px in ((-0.1, '−10', 8), (0.1, '+10', 46), (0.5, '+50', 86), (1.5, '≥ +150', 128)):
    lx.scatter(px, 0.5, s=siz(d), color=col(d), ec=lighten(INK, 0.3), lw=0.4, clip_on=False)
    lx.text(px + 6 + 3.5 * min(1, abs(d) / 1.5) ** 0.5, 0.46, t_, fontsize=7.6, va='center')
# (e) settings chosen on another network of the same kind
ax = box(fig, 3.42, B1, 1.50, h)
TR = J('transfer')
G = {k: comparison(k) for k in NETS}
blk_ = lambda k: min(best(G[k], m)[0] for m in RELATIVE + LEARNED)
rul = lambda k: min(average(G[k], m) for m in RULES)
for x, k in enumerate(NETS):
    n0 = average(G[k], 'No correction') / 100
    o_ = [np.mean(v) / n0 for q, v in TR.items() if q.endswith('>' + k)]
    ax.plot([x - 0.30, x + 0.30], [blk_(k) / n0] * 2, color=OCHRE, lw=1.6, zorder=3)
    ax.plot([x - 0.30, x + 0.30], [rul(k) / n0] * 2, color=SAGE, lw=1.6, zorder=3)
    ax.scatter(x - 0.12, average(G[k], 'PLATO') / n0, s=24, color=RED, ec='white', lw=0.5, zorder=6)
    ax.scatter([x + 0.14] * len(o_), o_, s=22, marker='D', color='white', ec=RED, lw=1.0, zorder=6)
    print(
        k,
        'own',
        round(average(G[k], 'PLATO') / n0),
        'other',
        np.round(o_),
        'rule',
        round(rul(k) / n0),
        'blind',
        round(blk_(k) / n0),
    )
ax.set_xlim(-0.55, 4.55)
ax.set_ylim(0, 168)
ax.set_yticks([0, 50, 100])
ax.set_xticks(range(5), [SHORT[k] for k in NETS])
ax.tick_params(axis='x', length=0)
ax.set_ylabel('Remaining\nerror (%)', labelpad=1, linespacing=1.0)
lab(ax, 'e', 'Transferred settings', dx=-0.12)
hh = [
    Line2D([], [], color=OCHRE, lw=1.6, label='best blind'),
    Line2D([], [], color=SAGE, lw=1.6, label='best rule'),
    Line2D([], [], color=RED, lw=0, marker='o', ms=4.4, mec='white', mew=0.4, label='own'),
    Line2D([], [], color='white', lw=0, marker='D', ms=3.9, mec=RED, mew=0.9, label='other'),
]
ax.legend(
    handles=hh,
    loc='upper center',
    bbox_to_anchor=(0.5, 1.03),
    ncol=2,
    columnspacing=0.8,
    handlelength=1.1,
    handletextpad=0.35,
    labelspacing=0.12,
    borderaxespad=0,
    fontsize=7.3,
)
# (f) correction of the newest readings, without any later data
ax = box(fig, 5.55, B1, 1.55, h)
rt = lambda v: np.sqrt(np.mean(np.square(v)))
for i, k in enumerate(NETS):
    R_ = J('online_' + k)
    n0 = rt([r['No correction'] for r in R_])
    a, b_ = (
        100 * rt([r['PLATO, data so far'] for r in R_]) / n0,
        100 * rt([r['PLATO, full record'] for r in R_]) / n0,
    )
    vbar(ax, i - 0.21, a, SLATE, 0.36)
    vbar(ax, i + 0.21, b_, RED, 0.36)
    print(k, 'newest', round(a, 1), 'full record', round(b_, 1))
ax.set_xlim(-0.6, 4.6)
ax.set_ylim(0, 74)
ax.set_yticks([0, 25, 50])
ax.set_xticks(range(5), [SHORT[k] for k in NETS])
ax.tick_params(axis='x', length=0)
ax.set_ylabel('Remaining\nerror (%)', labelpad=1, linespacing=1.0)
lab(ax, 'f', 'Newest readings', dx=-0.12)
ax.text(-0.5, 66, 'data so far', color='#55606E', fontsize=7.6, va='center')
ax.text(1.95, 66, 'full record', color=RED, fontsize=7.6, va='center')
save(fig, 'fig_mechanism')
