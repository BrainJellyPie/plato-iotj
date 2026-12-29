"""Results as the figures and tables use them."""

import json, os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.environ.get('PLATO_RESULTS', os.path.join(ROOT, 'results'))
NETS = ['samoylov', 'bayelva', 'arho', 'freiburg', 'safe']
SHORT = dict(samoylov='Sam', bayelva='Bay', arho='AmR', freiburg='Fre', safe='Bor')
NAME = dict(samoylov='Samoylov', bayelva='Bayelva', arho='American R.', freiburg='Freiburg', safe='Borneo')
RELATIVE = ['Consensus', 'Subspace', 'Subspace SBL', 'Neighbor Kalman', 'Homogenization', 'Seasonal matching']
LEARNED = ['PRNet', 'VAE', 'STGNN', 'iTransformer']
BLIND = RELATIVE + LEARNED
RULES = ['Percentile rule', 'T', 'T+M']
VERSIONS = ['first', 'second', 'third']


def J(n):
    with open(os.path.join(OUT, n + '.json')) as h:
        return json.load(h)


def Z(n):
    return np.load(os.path.join(OUT, n + '.npz'), allow_pickle=True)


def comparison(k, kind=''):
    """Main comparison of one network. T and T+M take the version of the rule with the smallest mean error, each by itself."""
    d = J('main_' + k + kind)
    for t in ('T', 'T+M'):
        v = min(VERSIONS, key=lambda v: np.mean([r[f'{t}|{v}']['all'] for r in d['rows']]))
        for r in d['rows']:
            r[t] = r[f'{t}|{v}']
    return d


def average(d, m, key='all'):
    v = [r[m][key] for r in d['rows'] if r[m][key] is not None]
    return float(np.mean(v)) if v else np.nan


def best(d, m, key='all'):
    """Relative and learned methods: the better of the versions with and without the shrinkage factor in this network."""
    s = m + ' (shrunk)'
    n = s if s in d['rows'][0] and average(d, s) < average(d, m) else m
    return average(d, n, key), n


def versions(o):
    """Names of the blind methods in one realization, with and without the shrinkage factor."""
    return [n for n in o if n.replace(' (shrunk)', '') in BLIND]


def blind(o):
    """Smallest mean error among the blind methods for one test, from a list of realizations."""
    f = lambda n: float(np.mean([q[n] for q in o]))
    n = min(versions(o[0]), key=f)
    return f(n), n
