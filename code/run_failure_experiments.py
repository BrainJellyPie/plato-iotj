"""One sensor in five fails alone: on top of the standard drift it jumps by twice the shared amplitude at a random time.

usage: python run_failure_experiments.py [network ...]
"""

from common import *

VARIANTS = {'PLATO': {}, 'no safeguard': dict(relock=False), 'no shared drift': dict(shared=False)}
for k in chosen(NETS):
    D = net(k)
    X, E0, ep, R = D['X'], D['E0'], epochs(D), reach(D)
    T, N = X.shape
    rows = []
    for sd in SEEDS[:5]:
        r = np.random.default_rng(9000 + sd)
        B = networks.drift(T, N, E0, *standard(D), sd)[0]
        u = np.where(R)[0]
        f = r.choice(u, max(1, round(0.2 * len(u))), replace=False)
        t = r.uniform(0.15, 0.7, len(f))
        for j, q in zip(f, t):
            B[int(E0 + q * (T - E0)) :, j] += r.choice([-1, 1]) * 2 * standard(D)[0]
        B = cap(D, B)
        M = {n: plato.track(X + B, D, sd, **v)[0] for n, v in VARIANTS.items()}
        M['No correction'] = np.zeros((len(ep), N))
        M['T+M'] = bl.rule(X + B, E0, ep, D, 'first', mean=True)
        o = np.setdiff1d(np.arange(N), f)
        q = {}
        for n, S in M.items():
            s = score(D, B, S, R)
            e = np.array(s['sensor'])
            q[n] = dict(
                all=s['all'],
                failed=float(np.sqrt((e[f] ** 2).mean())),
                others=float(np.sqrt((e[o] ** 2).mean())),
            )
        rows.append(q)
    save('failure_' + k, rows)
    print(
        k,
        {n: [round(mean([q[n][a] for q in rows]), 3) for a in ('all', 'failed', 'others')] for n in rows[0]},
        flush=True,
    )
