"""PLATO without single parts, and with a one-variable classifier. usage: python run_component_experiments.py [network ...]"""

from sklearn.linear_model import LogisticRegression
from common import *


class Length:
    """Logistic regression on the length of the stationary period alone."""

    def __init__(s, **k):
        s.m = LogisticRegression()

    def fit(s, F, t):
        s.m.fit(F[:, 2:3], t)
        return s

    def predict_proba(s, F):
        return s.m.predict_proba(F[:, 2:3])


VARIANTS = {
    'full': {},
    'no classifier': dict(rec=dict(learnt=False)),
    'one-variable classifier': None,
    'no plausibility check': dict(rec=dict(physics=False)),
    'no shared drift': dict(shared=False),
    'no backward pass': dict(smooth=False),
    'no common-shift step': dict(vote=False),
    'fixed rates and levels': dict(learn=False),
}
TREES = plato.HistGradientBoostingClassifier
for k in chosen(NETS):
    D = net(k)
    R, (a, b), res = reach(D), standard(D), dict(network=D['name'], rows={})
    for reg, m, draws in (('standard', 1.0, SEEDS), ('tripled', 3.0, SEEDS[:5])):
        for n, kw in VARIANTS.items():
            plato.HistGradientBoostingClassifier = Length if kw is None else TREES
            q = []
            for sd in draws:
                B = drift(D, sd, m * a, b)
                q.append(score(D, B, plato.track(D['X'] + B, D, sd, **(kw or {}))[0], R)['all'])
            res['rows'][f'{reg}|{n}'] = q
            print(k, reg, n, round(mean(q), 3), flush=True)
            save('components_' + k, res)
    plato.HistGradientBoostingClassifier = TREES
