"""Average precision with which plateaus are told from ordinary stationary periods after the sensors have drifted.

usage: python run_classifier_analysis.py
"""

from sklearn.metrics import average_precision_score
from common import *

train = {}
for k in NETS:  # training sets of all networks, for the classifier that never saw the network under test
    D = net(k)
    t = plato.stalls(D['X'], D)
    plato.recognise(t, D)
    train[k] = t['train']
out = {}
for k in NETS:
    D = net(k)
    X, We, tol = D['X'], D['E0'] // D['win'], 0.08 if D['kind'] == 'soil' else 2.5
    q = {}
    for sd in SEEDS[:3]:
        _, _, tr = plato.track(X + drift(D, sd), D, sd)
        tk = tr.tk
        ok = tk['ok'].copy()
        ok[:We] = False
        y = (np.abs(plato.stalls(X, D)['L'] - tr.beta) < tol) & (tk['run'] >= D['stay']) & tr.anc
        I = ok & tr.anc[None]
        P = np.zeros(ok.shape)
        P[tk['ok']] = tk['model'].predict_proba(tk['F'][tk['ok']])[:, 1]
        Z = [train[z] for z in NETS if z != k and net(z)['kind'] == D['kind']]
        m = plato.HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.06,
            max_leaf_nodes=12,
            min_samples_leaf=15,
            l2_regularization=2.0,
            random_state=0,
        )
        m.fit(np.concatenate([z[0] for z in Z]), np.concatenate([z[1] for z in Z]))
        Po = np.zeros(ok.shape)
        Po[tk['ok']] = m.predict_proba(tk['F'][tk['ok']])[:, 1]
        for n, v in {
            'distance to the plateau level': -np.abs(tk['L'] - tr.beta),
            'plausibility check': tk['ad'] * 1.0 + 1e-6 * np.nan_to_num(tk['run']),
            'classifier': P,
            'classifier and check': P * tk['ad'],
            'weight': tr.w,
            'classifier of other networks': Po * tk['ad'],
        }.items():
            q.setdefault(n, []).append(float(average_precision_score(y[I], np.nan_to_num(v[I], nan=-99))))
    out[k] = q
    print(k, {n: round(mean(v), 3) for n, v in q.items()}, flush=True)
save('classifier', out)
