"""Error of the newest ten days when only the data recorded so far are available. usage: python run_online_experiments.py [network ...]"""

from common import *

for k in chosen(NETS):
    D = net(k)
    X, E0, b = D['X'], D['E0'], 240
    T, N = X.shape
    rows = []
    for sd in SEEDS[:5]:
        B = drift(D, sd)
        Y = X + B
        M = {
            'No correction': np.zeros((len(epochs(D)), N)),
            'PLATO, full record': plato.track(Y, D, sd)[0],
            **blind(Y, D, sd),
        }
        for e in range(E0 // b + 3, T // b, 9 if D['kind'] == 'soil' else 4):  # one day every 90 or 40 days
            t = e * b
            S = plato.track(Y[:t], {**D, 'X': X[:t], 't': D['t'][:t]}, sd)[0]
            m = np.isfinite(X[t - b : t]).any(0)
            tb = np.nanmean(np.where(np.isfinite(X[t - b : t]), B[t - b : t], np.nan), 0)
            r = {n: rms((Q[e - 1] - tb)[m]) for n, Q in M.items()}
            rows.append({'draw': sd, 'interval': e, 'PLATO, data so far': rms((S[e - 1] - tb)[m]), **r})
    save('online_' + k, rows)
    f = lambda n: round(float(np.sqrt(np.mean([r[n] ** 2 for r in rows]))), 3)
    print(
        k,
        len(rows),
        {n: f(n) for n in ('No correction', 'PLATO, data so far', 'PLATO, full record')},
        flush=True,
    )
