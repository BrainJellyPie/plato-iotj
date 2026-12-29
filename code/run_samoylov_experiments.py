"""Real drift, Samoylov 2002 to 2019: the freezing reading of withheld thermometers before and after the correction.

Half of the thermometers with plateaus are hidden from the search for plateaus in all years, the calibrated one included.
usage: python run_samoylov_experiments.py
"""

from common import *

DIVISIONS = 40


def track_hidden(Y, D, hidden):
    tk = plato.stalls(Y, D)
    tk['ok'][:, hidden] = False
    P, beta, vb, anc = plato.recognise(tk, D, 0)
    return plato.Tracker(tk, P, beta, vb, D, own=anc).fit()[0]


D = networks.samoylov_real()
X, E0, ep = D['X'], D['E0'], epochs(D)
O = bl.threshold_rule(X, E0, ep, D, th=0.12, dated=True)  # change of the freezing reading in every autumn
O[ep < E0] = np.nan
obs = np.where(np.isfinite(O).sum(0) >= 8)[0]
yr = np.arange(len(O)) / 36.525
late = yr >= 8  # autumns from 2010 on
np.savez(os.path.join(OUT, 'freezing_readings.npz'), O=O[:, obs], yr=yr, sensors=np.array(D['sensors'])[obs])
T = {'T+M|' + v: bl.rule(X, E0, ep, D, v) for v in bl.VERSIONS}
M = blind(X, D)
by = lambda Z: [float(np.nanmedian(Z[(yr >= y) & (yr < y + 1)])) for y in range(1, 17)]
rows = []
for q in range(DIVISIONS):
    p = np.random.default_rng(q).permutation(obs)
    hid = np.zeros(X.shape[1], bool)
    hid[p[: len(p) // 2]] = True
    vis = obs[~hid[obs]]
    H = O[:, hid]
    S = {'No correction': np.zeros_like(H), 'PLATO': track_hidden(X, D, hid)[:, hid]}
    S.update(
        {n: Z[:, vis].mean(1)[:, None] for n, Z in T.items()}
    )  # the rule sees only the other thermometers
    S.update({n: Z[:, hid] for n, Z in M.items()})
    r = {}
    for n, Z in S.items():
        E = H - Z
        r[n] = dict(by=by(E), median=float(np.nanmedian(E[late])), rms=rms(E[late]))
    a, b = np.nanmean(np.abs(H[late]), 0), np.nanmean(np.abs((H - S['PLATO'])[late]), 0)
    r['closer'] = float(np.mean(b < a))  # share of the hidden thermometers that PLATO moves closer to zero
    rows.append(r)
save('samoylov', dict(sensors=len(obs), rows=rows))
print(
    len(obs),
    'thermometers with plateaus in at least eight years, share closer to zero',
    round(mean([r['closer'] for r in rows]), 3),
)
for n in rows[0]:
    if n != 'closer':
        print(
            n,
            'median',
            round(mean([abs(r[n]['median']) for r in rows]), 3),
            'rms',
            round(mean([r[n]['rms'] for r in rows]), 3),
            flush=True,
        )
