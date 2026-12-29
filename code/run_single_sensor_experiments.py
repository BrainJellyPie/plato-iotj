"""The case for which blind methods are made: one sensor in ten drifts by itself, all others stay correct.

usage: python run_single_sensor_experiments.py [network ...]
"""

from common import *

for k in chosen(NETS):
    D = net(k)
    X, E0, ep, R = D['X'], D['E0'], epochs(D), reach(D)
    N, A = X.shape[1], standard(D)[0]
    rows = []
    for sd in SEEDS[:5]:
        j = np.random.default_rng(700 + sd).choice(N, max(1, round(0.1 * N)), replace=False)
        B = np.zeros(X.shape)
        B[:, j] = networks.drift(*X.shape, E0, 0.0, A, sd)[0][:, j]
        B[:, j] *= A / np.maximum(np.abs(B[:, j]).max(0), 1e-9)
        B = cap(D, B)
        Y = X + B
        M = {
            'No correction': np.zeros((len(ep), N)),
            'PLATO': plato.track(Y, D, sd)[0],
            'T': bl.rule(Y, E0, ep, D, 'first'),
        }
        M.update(blind(Y, D, sd))
        o = np.setdiff1d(np.arange(N), j)
        q = {}
        for n, S in M.items():
            s = np.array(score(D, B, S, R)['sensor'], float)
            q[n] = [
                float(np.sqrt(np.nanmean(s[i] ** 2))) for i in (j, o)
            ]  # drifting sensors, correct sensors
        rows.append(q)
    save('single_' + k, rows)
    print(k, {n: [round(mean([q[n][i] for q in rows]), 3) for i in (0, 1)] for n in rows[0]}, flush=True)
