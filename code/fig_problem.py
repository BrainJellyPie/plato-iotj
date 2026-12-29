"""Fig. 1: drift, shared drift and natural fixed points in field records, without any added drift."""

from figstyle import *
from figdata import *
from scipy.stats import gaussian_kde

F = Z('figure_data')
H = 1.84
fig = plt.figure(figsize=(W, H))
b, h = 0.355, 1.300  # inches
# (a) the freezing plateau of one thermometer walks away
ax = box(fig, 0.37, b, 1.28, h)
yrs = list(range(1999, 2012))
g = np.linspace(-1.2, 3.7, 400)
for i, y in enumerate(yrs):
    v = F[f'autumn {y}']
    z = len(yrs) - 1 - i
    c = YEAR(i / (len(yrs) - 1))
    if len(v) < 50:
        continue
    d = gaussian_kde(v, 0.07)(g)
    d = d / d.max() * 2.1
    ax.fill_between(g, z, z + d, color=lighten(c, 0.25), lw=0, alpha=0.93, zorder=10 + i)
    ax.plot(g, z + d, color='white', lw=1.5, zorder=10.1 + i)
    ax.plot(g, z + d, color=c, lw=0.8, zorder=10.2 + i)
ax.axvline(0, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=40)
ax.set_xlim(-1.2, 3.7)
ax.set_ylim(-0.1, len(yrs) + 1.2)
ax.set_yticks([len(yrs) - 1 - i for i in range(1, 13, 3)], [str(yrs[i]) for i in range(1, 13, 3)])
ax.tick_params(axis='y', length=0)
ax.spines['left'].set_visible(False)
ax.set_xticks([0, 1, 2, 3])
ax.set_xlabel('Freezing reading (°C)')
lab(ax, 'a', 'One thermometer', dx=-0.34)
# (b) one year of one thermometer: ordinary stationary periods and the plateau of the freezing soil
E = {n[5:]: F[n] for n in F.files if n.startswith('year_')}
ax = box(fig, 2.03, b, 1.36, h)
ax.plot(E['t'], E['y'], color='#9DB8CF', lw=1.0, zorder=2)
o = E['ok'] & (E['w'] < 0.5)
q = E['ok'] & (E['w'] >= 0.5)
ax.axhline(0, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.scatter(E['d'][o], E['L'][o], s=4.2, color=OCHRE, lw=0, zorder=4)
ax.scatter(E['d'][q], E['L'][q], s=5.5, color=RED, lw=0, zorder=5)
ax.set_xlim(0, 365)
ax.set_ylim(-11, 5.6)
ax.set_xticks([31, 123, 215, 304], ['Aug', 'Nov', 'Feb', 'May'])
ax.set_yticks([-10, -5, 0, 5])
ax.set_ylabel('Reading (°C)', labelpad=0)
halo(ax.text(118, 1.0, 'plateau', color=RED, fontsize=7.7, ha='center', va='bottom', zorder=9), 1.6)
halo(
    ax.text(228, -3.0, 'other stationary', color='#8A5E14', fontsize=7.7, ha='center', va='center', zorder=9),
    1.6,
)
halo(ax.text(228, -4.7, 'periods', color='#8A5E14', fontsize=7.7, ha='center', va='center', zorder=9), 1.6)
lab(ax, 'b', 'One year in soil', dx=-0.30)
# (c) shift shared by most thermometers of a station, by autumn
ax = box(fig, 3.86, b, 1.26, h)
V = Z('freezing_readings')
O_, yr = V['O'], V['yr']
yy = np.arange(2003, 2019)
L = np.array(
    [
        [
            (
                np.nanmean(O_[(yr >= y - 2002) & (yr < y - 2001), j])
                if np.isfinite(O_[(yr >= y - 2002) & (yr < y - 2001), j]).any()
                else np.nan
            )
            for y in yy
        ]
        for j in range(O_.shape[1])
    ]
)
for l_ in L:
    ax.plot(yy, l_, color='#9DB8CF', lw=0.6, zorder=2)
ax.axhline(0, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
m = np.nanmedian(L, 0)
ax.plot(yy, m, color=RED, lw=1.6, zorder=6)
halo(ax.text(2013.5, -0.255, 'median', color=RED, fontsize=7.7, ha='center'), 1.4)
ax.set_ylim(-0.42, 0.30)
ax.set_yticks([-0.4, -0.2, 0, 0.2], ['−0.4', '−0.2', '0', '0.2'])
ax.set_xlim(2002.6, 2018.4)
ax.set_xticks([2005, 2010, 2015])
ax.set_ylabel('Change of reading (°C)')
lab(ax, 'c', 'A shift most sensors share', dx=-0.30)
print('thermometers', len(L), 'median', np.round(m, 3))
# (d) the ceiling of moist air in raw readings
ax = box(fig, 5.57, b, 1.49, h)
T, X, Hh = F['rh_t'], F['rh_x'], F['rh_hist']
q = Hh / np.maximum(Hh.sum(1, keepdims=True), 1)
im = ax.pcolormesh(T, X, np.where(q > 0, q, np.nan).T ** 0.5, cmap=BLUES, rasterized=True, vmax=0.42)
x = np.linspace(-14, 26, 200)
ew = 6.112 * np.exp(17.62 * x / (243.12 + x))
ei = 6.112 * np.exp(22.46 * x / (272.62 + x))
ax.plot(x, np.where(x < 0, 100 * ei / ew, 100), color=RED, lw=1.3, zorder=5)
ax.set_ylim(60, 103)
ax.set_xlim(-14, 20)
ax.set_xticks([-10, 0, 10, 20])
ax.set_yticks([60, 80, 100])
ax.set_xlabel('Air temperature (°C)')
ax.set_ylabel('Reading (% RH)')
lab(ax, 'd', 'Ceiling of moist air')
halo(ax.text(-7.2, 88.5, 'saturation', color=RED, fontsize=7.7, va='top'), 1.6)
save(fig, 'fig_problem')
