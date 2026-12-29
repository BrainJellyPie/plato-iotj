"""Evaluation code shared by all experiments."""

import json, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines as bl, networks, plato

OUT = os.environ.get('PLATO_RESULTS', os.path.join(networks.ROOT, 'results'))
os.makedirs(OUT, exist_ok=True)
os.makedirs(networks.C, exist_ok=True)
NETS = list(networks.ALL)  # samoylov, bayelva, arho (American River), freiburg, safe (Borneo)
SEEDS = list(range(201, 211))[: int(os.environ.get('PLATO_RUNS', 10))]  # realizations of the drift


def net(k):
    """Hourly record of one network; built once from the prepared data and then read from the cache."""
    f = os.path.join(networks.C, f'net_{k}.pkl')
    if not os.path.exists(f):
        with open(f, 'wb') as h:
            pickle.dump(networks.ALL[k](), h)
    with open(f, 'rb') as h:
        return pickle.load(h)


def rms(z):
    z = z[np.isfinite(z)]
    return float(np.sqrt(np.mean(z**2))) if z.size else None


def mean(v):
    return float(np.mean(v))


def epochs(D):
    """Hour in the middle of every ten-day interval."""
    T = len(D['X'])
    nb = int(np.ceil(T / D['block']))
    return np.minimum(np.arange(nb) * D['block'] + D['block'] // 2, T - 1)


def reach(D):
    """Sensors that meet a fixed point in the record without added drift (used only to split the results)."""
    X = D['X']
    return np.abs(bl.expert(X + 1.0, D['E0'], epochs(D), D, X=X)).sum(0) > 0


def cap(D, B):
    """Humidity sensors deliver at most 100 % RH: the drift that is left in a reading is cut accordingly."""
    if D['kind'] != 'air':
        return B
    return np.where(np.isfinite(D['X']), np.minimum(B, 100.0 - D['X']), B)


def standard(D):
    """Largest shared and individual drift of the main comparison."""
    return networks.AMP[D['kind']]


def drift(D, draw, shared=None, single=None, kind='walk'):
    """Drift that is left in the readings after one realization has been added."""
    a, b = standard(D)
    a, b = a if shared is None else shared, b if single is None else single
    return cap(D, networks.drift(*D['X'].shape, D['E0'], a, b, draw, kind)[0])


def blind(Y, D, draw=0, shrunk=True):
    """Drift estimates of the ten blind methods, plain and with the shrinkage factor."""
    ep, A, M = epochs(D), standard(D), {}
    for n, f in bl.RELATIVE.items():
        M[n] = f(Y, D['E0'], ep, D, amp=A, seed=draw % 3)
        if shrunk:
            M[n + ' (shrunk)'] = bl.shrinkage(f, Y, D, A, draw % 3) * M[n]
    return M


def score(D, B, S, R):
    """RMSE of the corrected readings after the calibrated period: all sensors, both groups, the network mean, each sensor."""
    X = D['X']
    T = len(X)
    ev = np.arange(T) >= D['E0']
    E = np.where(np.isfinite(X), B - plato.up(S, T, D['block']), np.nan)[ev]
    per = np.sqrt(np.nanmean(E**2, 0))
    return dict(
        all=rms(E),
        reach=rms(E[:, R]),
        never=rms(E[:, ~R]),
        common=rms(np.nanmean(E, 1)),
        sensor=[round(float(v), 5) for v in per],
    )


def blocks(X, f=lambda q: np.nanmean(q, 0), width=240):
    """One value per ten-day interval and sensor."""
    return np.stack([f(X[b * width : (b + 1) * width]) for b in range(int(np.ceil(len(X) / width)))])


def save(name, o):
    with open(os.path.join(OUT, name + '.json'), 'w') as h:
        json.dump(o, h)


def load(name):
    with open(os.path.join(OUT, name + '.json')) as h:
        return json.load(h)


def chosen(names):
    """Networks named on the command line, or the given ones."""
    return sys.argv[1:] or names
