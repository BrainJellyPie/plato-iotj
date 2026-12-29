"""Settings chosen in one network and used in the others of the same medium. Needs the result of run_sensitivity_experiments.py.

Each setting takes the value (half, chosen, double) with the smallest error in the first network. usage: python run_transfer_experiments.py
"""

from common import *
from run_sensitivity_experiments import SETTINGS, change

Se, out = load('sensitivity'), {}
for a in NETS:
    pick = {
        n: (0.5, 1.0, 2.0)[int(np.argmin([Se[a][n][0], Se[a]['default'], Se[a][n][1]]))] for n in SETTINGS
    }
    for b in NETS:
        D = net(b)
        if a == b or net(a)['kind'] != D['kind']:
            continue
        D_, kw, R = dict(D), {}, reach(D)
        for n, f in pick.items():
            if f != 1.0:
                D_, w = change(D_, n, f)
                kw.update(w)
        v = []
        for sd in SEEDS:
            B = drift(D, sd)
            v.append(score(D, B, plato.track(D['X'] + B, D_, sd, **kw)[0], R)['all'])
        out[f'{a}>{b}'] = v
        print(a, '->', b, round(mean(v), 3), {n: f for n, f in pick.items() if f != 1.0}, flush=True)
        save('transfer', out)
