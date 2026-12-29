"""Later calibrated years: the record starts with the chosen year. usage: python run_calibration_year_experiments.py [network ...]"""

from common import *

for k in chosen(['samoylov', 'bayelva', 'arho']):
    D = net(k)
    out = {}
    for y in range(3 if k == 'arho' else 5):
        s = y * 8766
        X = D['X'][s:]
        ok = (np.isfinite(X).mean(0) > 0.5) & (np.isfinite(X[:8760]).mean(0) > 0.5)
        D_ = {
            **D,
            'X': X[:, ok],
            't': D['t'][s:],
            'cl': np.asarray(D['cl'])[ok],
            'sensors': np.asarray(D['sensors'])[ok],
        }
        R, ep, r = reach(D_), epochs(D_), {}
        for sd in SEEDS[:5]:
            B = drift(D_, sd)
            Y = D_['X'] + B
            Z = {'No correction': np.zeros((len(ep), int(ok.sum()))), 'PLATO': plato.track(Y, D_, sd)[0]}
            Z.update({'T+M|' + v: bl.rule(Y, D['E0'], ep, D_, v, mean=True) for v in bl.VERSIONS})
            for n, S in Z.items():
                r.setdefault(n, []).append(score(D_, B, S, R)['all'])
        out[y] = r
        print(k, y, int(ok.sum()), {n: round(mean(v), 3) for n, v in r.items()}, flush=True)
    save('calyear_' + k, out)
