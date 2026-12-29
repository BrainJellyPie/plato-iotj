"""Sensitivity to the settings: each is halved and doubled, all others kept. usage: python run_sensitivity_experiments.py"""

from common import *

SETTINGS = ['stay', 'horizon', 'margin', 'still', 'tol', 'near', 'r_tok', 'r_lvl', 'jump', 'prior', 'iters']


def change(D, n, f):
    """Settings of the network and options of the tracker after setting n has been multiplied by f."""
    D, kw = dict(D), {}
    if n == 'stay':
        D[n] = max(1, int(round(D[n] * f)))
    elif n == 'horizon':
        D['admit'] = (int(D['admit'][0] * f), D['admit'][1])
    elif n == 'margin':
        D['admit'] = (D['admit'][0], D['admit'][1] * f)
    elif n == 'jump':
        kw[n] = 1e-3 * (10 if f > 1 else 0.1)
    elif n == 'prior':
        kw[n] = 4.0 * f
    elif n == 'iters':
        kw[n] = int(12 * f)
    elif n:
        D[n] = D[n] * f
    return D, kw


if __name__ == '__main__':
    out = {}
    for k in NETS:
        D = net(k)
        R, Bs = reach(D), {sd: drift(D, sd) for sd in SEEDS[:3]}

        def error(n, f):
            D_, kw = change(D, n, f)
            return mean(
                [score(D, B, plato.track(D['X'] + B, D_, sd, **kw)[0], R)['all'] for sd, B in Bs.items()]
            )

        r = {'default': error(None, 1)}
        for n in SETTINGS:
            r[n] = [error(n, 0.5), error(n, 2.0)]
            print(k, n, [round(v / r['default'], 2) for v in r[n]], flush=True)
        out[k] = r
        save('sensitivity', out)
