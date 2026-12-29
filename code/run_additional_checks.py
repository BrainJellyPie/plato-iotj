"""Single values quoted in the text. usage: python run_additional_checks.py

plateaus    share of the sensors with a plateau in the calibrated period
saturation  share of the days on which a humidity sensor of Borneo reads at least 98 % RH
ice         ceiling of the air humidity that decreases below 0 degC, against a constant one
calibrated  labels, plateau levels and classifier learned only from the readings of the calibrated period
"""

from common import *


def track_calibrated(Y, D, seed):
    tk = plato.stalls(Y, D)
    tc = plato.stalls(Y[: D['E0']], D)
    _, beta, vb, anc = plato.recognise(tc, D, seed)
    H, m = D['admit'][0] * tk['day'], D['admit'][1]
    ad = (
        plato._melt(tk['L'], tk['run'], D['stay'], H, m)
        if D['kind'] == 'soil'
        else plato._ceiling(tk['L'], H, m)
    )
    P, ok = np.zeros(tk['L'].shape), tk['ok']
    P[ok] = tc['model'].predict_proba(tk['F'][ok])[:, 1] if tc['model'] is not None else tc['train'][1].mean()
    P[~ad] = 0.0
    return plato.Tracker(tk, P, beta, vb, D, own=anc).fit()[0]


out = {}
for k in NETS:
    D = net(k)
    X, R = D['X'], reach(D)
    r = dict(default=[], calibrated=[])
    for sd in SEEDS:
        B = drift(D, sd)
        S, _, tr = plato.track(X + B, D, sd)
        r['default'].append(score(D, B, S, R)['all'])
        r['calibrated'].append(score(D, B, track_calibrated(X + B, D, sd), R)['all'])
        if k == 'arho':
            r.setdefault('ice', []).append(
                score(D, B, plato.track(X + B, D, sd, dict(frost=True))[0], R)['all']
            )
        if sd == SEEDS[0]:
            r['plateaus'] = mean(tr.anc)
    if k == 'safe':
        d = np.nanmax(X[: D['E0'] // 24 * 24].reshape(-1, 24, X.shape[1]), 1)
        r['saturation'] = float(np.nanmean(np.where(np.isfinite(d), d >= 98, np.nan)))
    if k == 'arho':
        r['below zero'] = float(np.nanmean(D['TA'] < 0))
    out[k] = r
    print(k, {n: round(mean(v), 3) for n, v in r.items()}, flush=True)
    save('checks', out)
