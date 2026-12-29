"""Drift that hides a real change: the environment follows a curve and the sensors drift by the opposite curve.

usage: python run_hidden_change_experiments.py [network ...]
"""

from common import *
from run_change_experiments import difference, levels, real_change

for k in chosen(NETS):
    D = net(k)
    X, E0, ep, a = D['X'], D['E0'], epochs(D), levels(D)
    ev, rows = ep >= E0, []
    for sd in SEEDS[:5]:
        g = networks.drift(*X.shape, E0, standard(D)[0], 0.0, sd)[1]
        Xc = real_change(D, g, a)
        Y = Xc - g[:, None]
        if D['kind'] == 'air':
            Y = np.where(np.isfinite(X), np.minimum(Y, np.maximum(Xc, 100.0)), np.nan)
        H = difference(D, Y - Xc, ep)
        v = 'first' if D['kind'] == 'soil' else 'second'
        M = {
            'No correction': np.zeros(H.shape),
            'PLATO': plato.track(Y, D, sd)[0],
            'T+M': bl.rule(Y, E0, ep, D, v, mean=True),
        }
        M.update(blind(Y, D, sd))
        rows.append({n: rms((S - H)[ev]) for n, S in M.items()})
    save('hidden_' + k, rows)
    print(k, {n: round(mean([q[n] for q in rows]), 3) for n in rows[0]}, flush=True)
