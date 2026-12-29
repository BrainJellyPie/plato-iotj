"""Error that PLATO adds to records without any added drift. usage: python run_no_drift_experiments.py"""

from common import *

out = {}
for k in NETS:
    D = net(k)
    B, R = cap(D, np.zeros(D['X'].shape)), reach(D)
    out[k] = [score(D, B, plato.track(D['X'] + B, D, sd)[0], R)['all'] for sd in SEEDS[:3]]
    print(k, round(mean(out[k]), 3), flush=True)
save('nodrift', out)
