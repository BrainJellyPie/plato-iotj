"""Fig. 4: main comparison in five networks."""

from figstyle import *
from figdata import *
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

D = {k: comparison(k) for k in NETS}
H = 2.62
fig = plt.figure(figsize=(W, H))
M = ['No correction'] + RELATIVE + LEARNED + RULES + ['PLATO']
V = np.array([[best(D[k], m)[0] for k in NETS] for m in M])
base = V[0]
Q = V / base
# (a) table of errors, colored by the ratio to the error without correction
x0, wA, y0, hA = 1.50, 2.02, 0.04, 2.24
ax = box(fig, x0, y0, wA, hA)
n = len(M)
ax.set_xlim(-0.06, 5.06)
ax.set_ylim(n + 0.04, 0)
cm = LSC.from_list('t', ['#2C5479', '#7FA3BF', '#DCE5EA', '#FAF7F0', '#F3DECB', '#DB9A83', '#A8393A'])
nr = lambda q: float(np.clip((np.log2(q) + 2.6) / 5.2, 0, 1))
for i, m in enumerate(M):
    for j in range(5):
        c = cm(nr(Q[i, j]))
        lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        ax.add_patch(
            FancyBboxPatch(
                (j + 0.03, i + 0.06),
                0.94,
                0.88,
                boxstyle='round,pad=0,rounding_size=.10',
                mutation_aspect=2.4,
                fc=c,
                ec='white',
                lw=0.4,
            )
        )
        ax.text(
            j + 0.5,
            i + 0.53,
            f'{V[i, j]:.2f}',
            ha='center',
            va='center',
            fontsize=7.7,
            color='white' if lum < 0.56 else INK,
            fontweight='bold' if V[i, j] == V[:, j].min() else 'normal',
        )
    ax.text(
        -0.10,
        i + 0.53,
        {'T': 'Threshold rule (T)', 'T+M': 'with mean (T+M)'}.get(m, m),
        ha='right',
        va='center',
        fontsize=7.7,
        color=RED if m == 'PLATO' else INK,
    )
for a, b, t, c in ((1, 7, 'relative', STEEL), (7, 11, 'learned', OCHRE), (11, 14, 'rules', SAGE)):
    ax.plot([-3.28, -3.28], [a + 0.15, b - 0.15], color=c, lw=2, clip_on=False)
    ax.text(-3.34, (a + b) / 2, t, rotation=90, ha='right', va='center', fontsize=7.7, color=INK)
for j, k in enumerate(NETS):
    ax.text(j + 0.5, -0.12, SHORT[k], ha='center', va='bottom', fontsize=7.7)
for a, b, t in ((0, 2, '°C'), (2, 5, '% RH')):
    ax.plot([a + 0.08, b - 0.08], [-1.12, -1.12], color=INK, lw=0.6, clip_on=False)
    ax.text((a + b) / 2, -1.26, t, ha='center', va='bottom', fontsize=7.7)
ax.axis('off')
yt = 1 - 0.135 / H
fig.text(0.03 / W, yt, '(a)', fontsize=9, fontweight='bold')
fig.text(0.255 / W, yt, 'Error after correction', fontsize=8.6, fontweight='medium')
T1, B1, h = 1.625, 0.355, 0.80
# (b) what is left of the error of every sensor
ax = box(fig, 3.98, T1, 1.52, h)
r = np.random.default_rng(1)
for i, k in enumerate(NETS):
    b = np.mean([q['No correction']['sensor'] for q in D[k]['rows']], 0)
    for m, c, sg in (('T+M', SAGE, -1), ('PLATO', RED, 1)):
        v = 100 * np.mean([q[m]['sensor'] for q in D[k]['rows']], 0) / b
        lv = np.log10(np.clip(v, 4, 400))
        g = np.linspace(0.55, 2.35, 200)
        f = gaussian_kde(lv, 0.35)(g)
        f = f / f.max() * 0.36
        ax.fill_betweenx(10**g, i + sg * 0.03, i + sg * (0.03 + f), color=lighten(c, 0.60), lw=0, zorder=2)
        ax.scatter(
            i + sg * (0.07 + 0.22 * r.random(len(v)) * np.interp(lv, g, f) / 0.36),
            10**lv,
            s=2.4,
            color=c,
            lw=0,
            alpha=0.9,
            zorder=4,
        )
        ax.plot([i + sg * 0.04, i + sg * 0.40], [np.median(v)] * 2, color=INK, lw=1.1, zorder=6)
ax.axhline(100, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
ax.set_yscale('log')
ax.set_ylim(5, 260)
ax.set_yticks([10, 30, 100], ['10', '30', '100'])
ax.minorticks_off()
ax.set_xlim(-0.5, 4.5)
ax.set_xticks(range(5), [SHORT[k] for k in NETS])
ax.tick_params(axis='x', length=0)
ax.set_ylabel('Remaining error (%)')
lab(ax, 'b', 'Every sensor', dx=-0.08)
# (c) sensors that never meet a fixed point
ax = box(fig, 6.02, T1, 1.09, h)
ms = [
    ('No correction', SLATE, None),
    ('T', lighten(SAGE, 0.45), '////'),
    ('T+M', SAGE, None),
    ('PLATO', RED, None),
]
x = 0
tk = []
for k in ('samoylov', 'bayelva'):
    for i, (m, c, ht) in enumerate(ms):
        v = [q[m]['never'] for q in D[k]['rows']]
        vbar(ax, x + i * 0.84, np.mean(v), c, 0.74)
        ax.errorbar(
            x + i * 0.84, np.mean(v), np.std(v), color=INK, lw=0.6, capsize=1.1, capthick=0.6, zorder=7
        )
        if ht:
            ax.add_patch(
                Rectangle(
                    (x + i * 0.84 - 0.37, 0), 0.74, np.mean(v), fc='none', ec=c, lw=0.3, hatch=ht, zorder=4.5
                )
            )
        print(k, m, round(np.mean(v), 3))
    tk.append((x + 1.26, NAME[k]))
    x += 4.1
ax.set_xlim(-0.6, x - 1.0)
ax.set_ylim(0, 1.12)
ax.set_xticks([t for t, _ in tk], [l_ for _, l_ in tk])
ax.set_yticks([0, 0.5, 1], ['0', '0.5', '1'])
ax.tick_params(axis='x', length=0)
ax.set_ylabel('Error (°C)', labelpad=1)
lab(ax, 'c', 'No own fixed point', dx=-0.33)
# (d,e) drift of realistic size, shared and individual part equally large
for ax, k, c_ in (
    (box(fig, 3.98, B1, 1.26, h), 'samoylov', 'd'),
    (box(fig, 5.85, B1, 1.26, h), 'bayelva', 'e'),
):
    S = J('size_' + k)
    xs = np.array(S['x'], float)
    g = lambda m: np.array([np.mean([q[m] for q in o]) for o in S['y']])
    ax.plot(xs, g('No correction'), color=SLATE, lw=1.0, ls=(0, (1, 1.2)), zorder=2)
    ax.plot(
        xs,
        [blind(o)[0] for o in S['y']],
        color=OCHRE,
        lw=1.1,
        marker='D',
        ms=3,
        mec='white',
        mew=0.4,
        zorder=3,
    )
    ax.plot(
        xs,
        g('T+M'),
        color=SAGE,
        lw=1.1,
        ls=(0, (3.2, 1.6)),
        marker='s',
        ms=3.1,
        mec='white',
        mew=0.4,
        zorder=4,
    )
    ax.plot(xs, g('PLATO'), color=RED, lw=1.5, marker='o', ms=3.8, mec='white', mew=0.4, zorder=5)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(xs, [f'{v:g}' for v in xs])
    ax.minorticks_off()
    ax.set_ylim(0.022, 0.62)
    ax.set_yticks([0.03, 0.1, 0.3], ['0.03', '0.1', '0.3'])
    ax.set_xlabel('Largest drift (°C)')
    ax.set_ylabel('Error (°C)', labelpad=1)
    lab(ax, c_, NAME[k], dx=-0.08 if c_ == 'd' else -0.16)
hs = [
    Line2D([], [], color=SLATE, lw=1.0, ls=(0, (1, 1.2)), label='no correction'),
    Line2D([], [], color=OCHRE, lw=1.1, marker='D', ms=3, mec='white', mew=0.4, label='best blind method'),
    Line2D(
        [], [], color=SAGE, lw=1.1, ls=(0, (3.2, 1.6)), marker='s', ms=3.1, mec='white', mew=0.4, label='T+M'
    ),
    Line2D([], [], color=RED, lw=1.5, marker='o', ms=3.8, mec='white', mew=0.4, label='PLATO'),
]
fig.legend(
    handles=hs,
    loc='center right',
    bbox_to_anchor=(0.995, (B1 + h + 0.245) / H),
    ncol=4,
    columnspacing=1.1,
    handlelength=1.35,
    handletextpad=0.3,
    borderpad=0,
    borderaxespad=0,
    fontsize=7.2,
)
save(fig, 'fig_results')
