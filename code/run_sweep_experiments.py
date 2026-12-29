"""Operating range: one condition at a time is varied. usage: python run_sweep_experiments.py [network ...]"""

import pandas as pd
from common import *


class Sweep:
    def __init__(s, k):
        s.k, s.D = k, net(k)
        s.X, s.E0 = s.D['X'], s.D['E0']
        s.T, s.N = s.X.shape
        s.A, s.R, s.ep = standard(s.D), reach(s.D), epochs(s.D)
        s.soil = s.D['kind'] == 'soil'
        s.version = (
            'first' if s.soil else 'second'
        )  # threshold rule used under all conditions except the size of the drift
        s.res = dict(network=s.D['name'])

    def draw(s, sd):
        return networks.drift(s.T, s.N, s.E0, *s.A, sd)[0]

    def run(s, Y, B, sd, mask=None, rec={}):
        """Errors without correction, with the threshold rule (T+M) and with PLATO."""
        if not s.soil:
            Y = np.minimum(Y, 100.0)
        B = cap(s.D, B)
        Z = bl.rule(Y, s.E0, s.ep, s.D, s.version)
        if mask is None:
            S = plato.track(Y, s.D, sd, rec)[0]
        else:  # stationary periods of the other sensors are withheld, also from the training of the classifier
            Z = Z * mask
            tk = plato.stalls(Y, s.D)
            tk['ok'][:, ~mask] = False
            P, beta, vb, anc = plato.recognise(tk, s.D, sd)
            S = plato.Tracker(tk, P, beta, vb, s.D, own=anc).fit()[0]
        return {
            n: score(s.D, B, Q, s.R)['all']
            for n, Q in (('No correction', np.zeros_like(S)), ('T+M', bl.with_mean(Z)), ('PLATO', S))
        }

    def amplitude(s, m, sd):
        B = networks.drift(s.T, s.N, s.E0, m * s.A[0], s.A[1], sd)[0]
        r = s.run(s.X + B, B, sd)
        B = cap(s.D, B)
        r.pop('T+M')
        r.update(
            {
                'T+M|' + v: score(s.D, B, bl.rule(s.X + B, s.E0, s.ep, s.D, v, mean=True), s.R)['all']
                for v in bl.VERSIONS
            }
        )
        return r

    def share(s, r, sd):
        """Total size of the drift divided between the shared and the individual part."""
        B = cap(s.D, networks.drift(s.T, s.N, s.E0, s.A[0] * r**0.5, s.A[0] * (1 - r) ** 0.5, sd)[0])
        Y = s.X + B
        o = s.run(Y, B, sd)
        o.update({n: score(s.D, B, S, s.R)['all'] for n, S in blind(Y, s.D, sd).items()})
        return o

    def anchors(s, K, sd):
        """Only K sensors meet a fixed point."""
        B, m, i = s.draw(sd), np.zeros(s.N, bool), np.where(s.R)[0]
        m[np.random.default_rng(sd).permutation(i)[:K]] = True
        return s.run(s.X + B, B, sd, mask=m)

    def rare(s, m, sd):
        """Fixed points are met only in every m-th year after the calibrated period."""
        B, D = s.draw(sd), s.D
        W = s.T // D['win']
        t = pd.DatetimeIndex(D['t'][: W * D['win'] : D['win']])
        t0 = pd.Timestamp(D['t'][s.E0])
        y = (t.year + (t.month > 6)) - (t0.year + (t0.month > 6))
        keep = (np.arange(W) * D['win'] < s.E0) | (np.asarray(y) % m == m - 1)
        r = s.run(s.X + B, B, sd, rec=dict(windows=keep))
        r.pop('T+M')  # the rule still sees the plateaus of all years
        return r

    def loss(s, p, sd):
        """Single readings are lost. The rule reads hour-to-hour changes, so its gaps are filled by straight lines."""
        B = cap(s.D, s.draw(sd))
        Y = np.where(np.random.default_rng(sd).random(s.X.shape) < p, np.nan, s.X + B)
        S = plato.track(Y, s.D, sd)[0]
        Yi = pd.DataFrame(Y).interpolate(limit=24, limit_area='inside').values
        Z = bl.rule(Yi, s.E0, s.ep, s.D, s.version, mean=True)
        return {
            n: score(s.D, B, Q, s.R)['all']
            for n, Q in (('No correction', np.zeros_like(S)), ('T+M', Z), ('PLATO', S))
        }

    def outage(s, p, sd):
        """Readings are lost in gaps of five days."""
        B, L = s.draw(sd), 120
        m = np.repeat(np.random.default_rng(sd).random((s.T // L + 1, s.N)) < p, L, 0)[: s.T]
        return s.run(np.where(m, np.nan, s.X + B), B, sd)

    def gain(s, g, sd):
        """The sensitivity of every sensor drifts linearly by up to g percent."""
        r = np.random.default_rng(sd)
        t = np.clip((np.arange(s.T) - s.E0) / (s.T - s.E0), 0, 1)[:, None]
        B = s.draw(sd) + np.nan_to_num(s.X - s.D['c']) * g / 100 * t * r.uniform(-1, 1, s.N)
        return s.run(s.X + B, B, sd)


for k in chosen(['samoylov', 'bayelva', 'arho']):
    s = Sweep(k)
    n = int(s.R.sum())
    for name, xs in dict(
        amplitude=[0.5, 1, 2],
        share=[0, 0.25, 0.5, 0.75, 1],
        anchors=[q for q in (1, 2, 4, 8, 16, 32) if q < n] + [n],
        rare=[1, 2, 3, 4],
        loss=[0, 0.2, 0.4, 0.6, 0.8, 0.9],
        outage=[0.2, 0.4, 0.6, 0.8],
        gain=[0, 2, 5, 10, 20],
    ).items():
        y = []
        for x in xs:
            y.append([getattr(s, name)(x, sd) for sd in SEEDS[:5]])
            print(
                k,
                name,
                x,
                {
                    m: round(mean([q[m] for q in y[-1]]), 3)
                    for m in y[-1][0]
                    if m in ('No correction', 'T+M', 'PLATO')
                },
                flush=True,
            )
        s.res[name] = dict(x=xs, y=y)
        save('sweep_' + k, s.res)
