"""Real drift, American River: offset of the sensors that were excluded from the main study from stable sensors of the same area.

usage: python run_american_river_experiments.py
"""

import pandas as pd
from common import *

D = networks.arho(clean=False)  # all sensors
X, E0, ep = D['X'], D['E0'], epochs(D)
T, N = X.shape
kept = set(net('arho')['sensors'])
excluded = np.array([s not in kept for s in D['sensors']])
M = {'PLATO': plato.track(X, D)[0], 'Percentile rule': bl.percentile_rule(X, E0, ep, D)}
M.update({'T+M|' + v: bl.rule(X, E0, ep, D, v, mean=True) for v in bl.VERSIONS})
M.update(blind(X, D, shrunk=False))
M = {n: plato.up(Z, T, 240) for n, Z in M.items()}
month, cl, h = np.asarray(pd.DatetimeIndex(D['t']).month), np.asarray(D['cl']), np.arange(T)
out = {}
for lo, hi in ((20, 50), (50, 80), (80, 95), (20, 95)):  # range of the median humidity of the stable sensors
    for g, js in (('excluded', np.where(excluded)[0]), ('kept', np.where(~excluded)[0])):
        a, est = [], {n: [] for n in M}
        for j in js:
            p = np.where((cl == cl[j]) & ~excluded & (np.arange(N) != j))[0]
            if len(p) == 0:
                continue
            m = np.nanmedian(X[:, p], 1)
            ok = np.isfinite(X[:, j]) & np.isfinite(m) & (m > lo) & (m < hi)
            d = X[:, j] - m
            e = {n: Z[:, j] - Z[:, p].mean(1) for n, Z in M.items()}
            for q in range(1, 13):
                c = ok & (h < E0) & (month == q)
                if c.sum() < 48:
                    continue
                for y in range(1, 4):
                    u = ok & (month == q) & (h >= 8760 * y) & (h < 8760 * (y + 1))
                    if u.sum() < 48:
                        continue
                    a.append(np.median(d[u]) - np.median(d[c]))
                    for n in M:
                        est[n].append(np.mean(e[n][u]))
        a = np.array(a)
        out[f'{g} {lo}-{hi}'] = {'No correction': rms(a), **{n: rms(a - np.array(v)) for n, v in est.items()}}
        print(
            g,
            lo,
            hi,
            'sensor-months',
            len(a),
            {n: round(v, 1) for n, v in out[f'{g} {lo}-{hi}'].items()},
            flush=True,
        )
save('american_river', out)
