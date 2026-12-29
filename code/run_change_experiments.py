"""Can a method tell drift from a change of the environment? The same slow curve is added once as drift and once as a real change.

In soil the real change leaves the freezing level untouched (latent heat), in air it scales the distance from saturation.
usage: python run_change_experiments.py [network ...]
"""

from common import *


def deepest(Y, E0, ep):
    """The three sensors with the smallest seasonal range are taken as constant; their mean change is the shared drift."""
    r = np.nanquantile(Y[:E0], 0.95, 0) - np.nanquantile(Y[:E0], 0.05, 0)
    M = bl._win(Y[:, np.argsort(r)[:3]], ep, 720)
    ce = ep < E0
    L = 36.525
    R = np.zeros(M.shape)
    for b in np.where(~ce)[0]:
        q = [c for c in np.where(ce)[0] if abs((b - c + L / 2) % L - L / 2) <= 3]
        R[b] = M[b] - np.nanmean(M[q], 0) if q else 0
    return np.repeat(np.nan_to_num(np.nanmean(R, 1, keepdims=True)), Y.shape[1], 1)


def levels(D):
    """Plateau level of each sensor in the calibrated period, 0 for sensors without one."""
    tr = plato.track(D['X'], D)[2]
    return np.where(tr.anc, tr.beta, 0.0)


def real_change(D, g, a):
    """Readings after the environment has changed along the curve g."""
    X = D['X']
    if D['kind'] == 'soil':
        Z = X + g[:, None] * np.minimum(1, np.abs(X - a) / 1.0)
        cross = np.sign(Z - a) != np.sign(X - a)
        return np.where(cross & np.isfinite(X), a, Z)
    d = 100 - X
    A = np.abs(g).max()
    k = A / np.nanmean(d[D['E0'] :])
    Z = 100 - np.maximum(d, 0) * (1 - k * g[:, None] / A) - np.minimum(d, 0)
    return np.where(np.isfinite(X), np.clip(Z, None, np.maximum(X, 100)), np.nan)


def altered(D, g, a, case):
    """Readings with the curve added as drift or as a real change, and the added difference in ten-day intervals."""
    X, ep = D['X'], epochs(D)
    if case == 'drift':
        Y = X + cap(D, np.repeat(g[:, None], X.shape[1], 1))
    else:
        Y = real_change(D, g, a)
    return Y, difference(D, Y - X, ep)


def difference(D, Q, ep):
    H = np.nan_to_num(blocks(np.where(np.isfinite(D['X']), Q, np.nan)))
    H[ep < D['E0']] = 0.0
    return H


def compare(S, H, ev):
    """Part removed (slope through the origin), error that remains, size of the estimate."""
    return [float((S[ev] * H[ev]).sum() / (H[ev] ** 2).sum()), rms((S - H)[ev]), rms(S[ev])]


if __name__ == '__main__':
    for k in chosen(NETS):
        D = net(k)
        X, E0, ep, a = D['X'], D['E0'], epochs(D), levels(D)
        ev = ep >= E0
        out = dict(x=list(standard(D)), rows={})
        for size in standard(D):  # the standard curve and a smaller one
            rows = []
            for sd in SEEDS if size == standard(D)[0] else SEEDS[:5]:
                g = networks.drift(*X.shape, E0, size, 0.0, sd)[1]
                r = {}
                for case in ('drift', 'change'):
                    Y, H = altered(D, g, a, case)
                    M = {
                        'PLATO': plato.track(Y, D, sd)[0],
                        'Percentile rule': bl.percentile_rule(Y, E0, ep, D),
                        'Deepest sensors': deepest(Y, E0, ep),
                    }
                    M.update({'T+M|' + v: bl.rule(Y, E0, ep, D, v, mean=True) for v in bl.VERSIONS})
                    M.update(blind(Y, D, sd))
                    r[case] = {n: compare(S, H, ev) for n, S in M.items()}
                    r[case]['size'] = rms(H[ev])
                rows.append(r)
            out['rows'][str(size)] = rows
            save('change_' + k, out)
            print(
                k,
                size,
                {
                    n: [round(mean([q[c][n][0] for q in rows]), 2) for c in ('drift', 'change')]
                    for n in rows[0]['drift']
                    if n != 'size'
                },
                flush=True,
            )
