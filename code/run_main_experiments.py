"""Comparison of all methods on ten realizations of the drift.

usage: python run_main_experiments.py walk|ageing [network ...]
walk is the standard drift, ageing is drift that starts fast and levels off.
"""

from common import *

FIRST = ['Consensus', 'Subspace', 'Subspace SBL', 'Neighbor Kalman', 'Homogenization', 'Seasonal matching']


def rules(Y, D, ep):
    """All versions of the threshold rule without (T) and with network mean (T+M)."""
    M = {}
    for v in bl.VERSIONS:
        M['T|' + v] = bl.rule(Y, D['E0'], ep, D, v)
        M['T+M|' + v] = bl.with_mean(M['T|' + v])
    return M


def combined(T, M):
    """Shared drift from the threshold rule and individual drift from a relative method (H), with the rule's own values where it has them (F)."""
    for v in bl.VERSIONS:
        Z = T['T|' + v]
        u = np.abs(Z).sum(0) > 0
        g = Z[:, u].mean(1, keepdims=True) if u.any() else np.zeros((len(Z), 1))
        for n in FIRST:
            for t in ('', ' (shrunk)'):
                S = M[n + t]
                H = g + S - S.mean(1, keepdims=True)
                yield f'H|{v}|{n}{t}', H
                H = H.copy()
                H[:, u] = Z[:, u]
                yield f'F|{v}|{n}{t}', H


if __name__ == '__main__':
    kind = sys.argv[1]
    for k in sys.argv[2:] or NETS:
        D = net(k)
        if kind == 'walk' and k == 'freiburg':
            # some gaps at the end of the calibrated period are filled from later readings, which contain the
            # drift, so the neural networks of this comparison are kept apart from those of the other experiments
            D['tag'] = kind
        X, E0, ep, R = D['X'], D['E0'], epochs(D), reach(D)
        name = 'main_' + k if kind == 'walk' else f'main_{k}_{kind}'
        res = dict(network=D['name'], N=X.shape[1], reach=int(R.sum()), seeds=SEEDS, rows=[])
        for sd in SEEDS:
            B0, g, _ = networks.drift(*X.shape, E0, *standard(D), sd, kind)
            B = cap(D, B0)
            Y = X + B
            S, s, tr = plato.track(Y, D, sd)
            M = {'No correction': np.zeros((len(ep), X.shape[1])), 'PLATO': S}
            M.update(blind(Y, D, sd))
            M['Percentile rule'] = bl.percentile_rule(Y, E0, ep, D)
            T = rules(Y, D, ep)
            M.update(T)
            r = {n: score(D, B, Z, R) for n, Z in M.items()}
            r['sign'] = float(g[E0:].mean())
            if kind == 'walk':
                r['combined'] = {n: score(D, B, H, R)['all'] for n, H in combined(T, M)}
            res['rows'].append(r)
            save(name, res)
            print(
                k,
                sd,
                {
                    n: round(r[n]['all'], 3)
                    for n in ('No correction', 'PLATO', 'T+M|first', 'iTransformer (shrunk)')
                },
                flush=True,
            )
            if sd == SEEDS[0] and kind == 'walk':  # one realization for the figures
                keep = {
                    n: M[n]
                    for n in ('PLATO', 'PRNet (shrunk)', 'iTransformer (shrunk)', 'Consensus (shrunk)')
                }
                np.savez_compressed(
                    os.path.join(OUT, name + '_example.npz'),
                    B=B0[ep],
                    sd=s,
                    L=tr.L.astype(np.float32),
                    w=tr.w.astype(np.float32),
                    ok=tr.tk['ok'],
                    beta=tr.beta,
                    **keep,
                )
