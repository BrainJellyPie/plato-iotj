"""Shared and individual drift of equal size. usage: python run_size_experiments.py [network ...]"""

from common import *

for k in chosen(['samoylov', 'bayelva', 'arho']):
    D = net(k)
    X, ep, R = D['X'], epochs(D), reach(D)
    soil = D['kind'] == 'soil'
    res = dict(network=D['name'], x=[0.05, 0.1, 0.2, 0.4, 0.8] if soil else [1.0, 2.0, 4.0, 8.0], y=[])
    for a in res['x']:
        o = []
        for sd in SEEDS[:5]:
            B = drift(D, sd, a, a)
            Y = X + B
            M = {
                'No correction': np.zeros((len(ep), X.shape[1])),
                'PLATO': plato.track(Y, D, sd)[0],
                'T+M': bl.rule(Y, D['E0'], ep, D, 'first' if soil else 'second', mean=True),
            }
            M.update(blind(Y, D, sd))
            o.append({n: score(D, B, S, R)['all'] for n, S in M.items()})
        res['y'].append(o)
        save('size_' + k, res)
        print(
            k,
            a,
            {n: round(mean([q[n] for q in o]), 3) for n in ('No correction', 'T+M', 'PLATO')},
            flush=True,
        )
