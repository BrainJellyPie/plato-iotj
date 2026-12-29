"""PLATO: absolute correction of drift in a sensor network from natural phase plateaus.

    y[t,i] = x[t,i] + b[t,i] + noise,        b[t,i] = g[t] + d[t,i]

A stall (short window in which a reading stands still) is either a phase plateau (s = 1), where the true value sits at the
fixed point c + beta_i, or an ordinary stall (s = 0). Everything is learnt from the calibrated epoch, in which b = 0.

  1  stalls        description of every candidate stall that no slow drift can change
  2  physics       melting: the first long stall on the way down after a thaw; saturation: nothing nearby rises above the level
  3  recogniser    gradient boosted trees, labels taken from the calibrated epoch
  4  common shift  the shift of the whole network that explains most stalls at once
  5  tracker       Kalman filter / smoother over (g, d_1..d_N) alternating with soft stall assignment and rate updates
"""

import numpy as np, warnings
from numba import njit
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings('ignore')
NAMES = (
    ['range', 'slope', 'dwell, tight', 'dwell, medium', 'dwell, wide']
    + [f'{k} {d} d' for d in (2, 6, 20) for k in ('before', 'after', 'crossing')]
    + ['network stillness', 'cluster stillness', 'range vs network', 'half-year rank']
)


# ================================================================ 1. stalls
@njit(cache=True)
def _win(Y, win, need):
    """Median level, 5-95 % range and end-to-start change of every window."""
    T, N = Y.shape
    W = T // win
    L = np.full((W, N), np.nan)
    R = L.copy()
    S = L.copy()
    h = max(1, win // 3)
    buf = np.empty(win)
    for i in range(N):
        for w in range(W):
            n = 0
            a = b = 0.0
            na = nb = 0
            for k in range(win):
                v = Y[w * win + k, i]
                if v == v:
                    buf[n] = v
                    n += 1
                    if k < h:
                        a += v
                        na += 1
                    if k >= win - h:
                        b += v
                        nb += 1
            if n < need:
                continue
            q = np.sort(buf[:n])
            L[w, i] = 0.5 * (q[(n - 1) // 2] + q[n // 2])
            x = 0.05 * (n - 1)
            lo = int(x)
            f = x - lo
            ql = q[lo] * (1 - f) + q[min(lo + 1, n - 1)] * f
            x = 0.95 * (n - 1)
            hi = int(x)
            f = x - hi
            R[w, i] = q[hi] * (1 - f) + q[min(hi + 1, n - 1)] * f - ql
            S[w, i] = b / nb - a / na if na and nb else 0.0
    return L, R, S


@njit(cache=True)
def _dwell(L, ok, d):
    """How long the level has stayed, and will stay, within d of its present value."""
    W, N = L.shape
    o = np.zeros((W, N))
    for i in range(N):
        for w in range(W):
            if not ok[w, i]:
                continue
            n = 1
            for st in (1, -1):
                k = w + st
                miss = 0
                while 0 <= k < W and miss < 2:
                    if L[k, i] != L[k, i]:
                        miss += 1
                    elif abs(L[k, i] - L[w, i]) < d:
                        n += 1
                        miss = 0
                    else:
                        break
                    k += st
            o[w, i] = n
    return o


@njit(cache=True)
def _rank(L, H):
    W, N = L.shape
    o = np.full((W, N), np.nan)
    for i in range(N):
        for w in range(W):
            v = L[w, i]
            if v != v:
                continue
            n = c = 0
            for k in range(max(0, w - H), min(W, w + H + 1)):
                u = L[k, i]
                if u == u:
                    n += 1
                    c += u < v
            o[w, i] = c / n
    return o


def need(Y, win):
    """A window counts when it holds three quarters of the readings that windows of this network usually hold."""
    W = len(Y) // win
    c = np.isfinite(Y[: W * win]).reshape(W, win, -1).sum(1)
    return max(3, int(0.75 * (np.median(c[c > 0]) if (c > 0).any() else win)))


def stalls(Y, D):
    win, still, cl = D['win'], D['still'], D['cl']
    L, R, S = _win(np.ascontiguousarray(Y), win, need(Y, win))
    W, N = L.shape
    good = np.isfinite(L)
    ok = good & (R < still)
    day = max(1, round(24 / win))

    def lagmean(a, b):
        P = np.stack([np.roll(L, -k, 0) for k in range(a, b + 1)])
        for q, k in enumerate(range(a, b + 1)):
            if k > 0:
                P[q, W - k :] = np.nan
            if k < 0:
                P[q, :-k] = np.nan
        return np.nanmean(P, 0)

    F = [np.log(R + 0.05 * still), S / still] + [np.log1p(_dwell(L, ok, still * q)) for q in (0.25, 0.5, 1.0)]
    for d in (2, 6, 20):
        b_ = np.tanh((L - lagmean(-d * day - day, -d * day)) / (4 * still))
        a_ = np.tanh((lagmean(d * day, d * day + day) - L) / (4 * still))
        F += [b_, a_, b_ * a_]
    q = np.where(good, ok, np.nan)
    F += [np.repeat(np.nanmean(q, 1, keepdims=True), N, 1)]
    c = np.zeros((W, N))
    for k in np.unique(cl):
        c[:, cl == k] = np.nanmean(q[:, cl == k], 1, keepdims=True)
    F += [
        c,
        np.log(R + 0.05 * still) - np.log(np.nanquantile(R, 0.8, axis=1, keepdims=True) + 0.05 * still),
        _rank(L, 90 * day),
    ]
    return dict(L=L, ok=ok, F=np.stack(F, -1).astype(np.float32), run=_dwell(L, ok, still / 2), day=day)


# ================================================================ 2. physics
@njit(cache=True)
def _melt(L, run, stay, H, m):
    """Refreezing happens once per winter, on the way down: the sensor was warmer than this level by m within the last H windows,
    and no earlier long stall of the same descent sits higher by m (that one would have been the phase change).
    """
    W, N = L.shape
    o = np.zeros((W, N), np.bool_)
    for i in range(N):
        for w in range(W):
            v = L[w, i]
            if v != v:
                continue
            warm = higher = False
            for k in range(max(0, w - H), w):
                if L[k, i] == L[k, i] and L[k, i] > v + m:
                    warm = True
                    if o[k, i] and run[k, i] >= 3 * stay:
                        higher = True  # a zero curtain lasts weeks
            o[w, i] = warm and not higher
    return o


@njit(cache=True)
def _ceiling(L, H, m):
    """Air cannot hold more than saturation: nothing within H windows around rises above the level by m."""
    W, N = L.shape
    o = np.zeros((W, N), np.bool_)
    for i in range(N):
        for w in range(W):
            v = L[w, i]
            if v != v:
                continue
            hi = -1e9
            for k in range(max(0, w - H), min(W, w + H + 1)):
                if L[k, i] == L[k, i] and L[k, i] > hi:
                    hi = L[k, i]
            o[w, i] = hi < v + m
    return o


# ================================================================ 3. recogniser
def recognise(
    tk, D, seed=0, nmin=4, physics=True, learnt=True, frost=False, drop=(), extra=(), only=None, windows=None
):
    """Returns the probability P that a stall is a phase plateau, the plateau level beta of each sensor and its variance."""
    L, ok, F = tk['L'], tk['ok'], tk['F']
    c, tol, near = D['c'], D['tol'], D['near']
    We = D['E0'] // D['win']
    N = L.shape[1]
    H, m = D['admit'][0] * tk['day'], D['admit'][1]
    ad = (
        (_melt(L, tk['run'], D['stay'], H, m) if D['kind'] == 'soil' else _ceiling(L, H, m))
        if physics
        else np.ones_like(ok)
    )
    ca = ok[:We] & ad[:We] & (tk['run'][:We] >= D['stay'])
    tk['kappa'] = 0.0
    if (
        frost and D.get('TA') is not None
    ):  # optional: below 0 degC the ceiling bends towards saturation over ice, slope learnt while calibrated
        from networks import ice_deficit

        q = np.nan_to_num(ice_deficit(_win(np.ascontiguousarray(D['TA']), D['win'], 1)[0][: len(L)]))
        Le = L[:We]
        m = ca & (np.abs(Le - np.nanmedian(np.where(ca & (Le > c - near), Le, np.nan), 0)) < near / 2)
        if (m & (q[:We] > 1)).sum() > 30:
            j = np.where(m)[1]
            cen = lambda v: v - (np.bincount(j, v, N) / np.maximum(np.bincount(j, minlength=N), 1))[j]
            x, z = cen(q[:We][m]), cen(Le[m])
            tk['kappa'] = float(np.clip(-(x @ z) / (x @ x), 0, 1))
            L = tk['L'] = L + tk['kappa'] * q
    Le = L[:We]
    beta = np.full(N, np.nan)
    vb = np.full(N, np.nan)
    bw = tol / 2
    gr = np.arange(c - near, c + near + bw / 4, bw / 4)
    for i in range(N):
        z = Le[ca[:, i] & (np.abs(Le[:, i] - c) < near), i]
        if len(z) < nmin:
            continue
        m = gr[np.exp(-0.5 * ((gr[:, None] - z) / bw) ** 2).sum(1).argmax()]
        k = np.abs(z - m) < tol
        if k.sum() >= nmin:
            beta[i] = np.median(z[k])
            vb[i] = np.var(z[k]) / k.sum() + (tol / 6) ** 2
    anc = np.isfinite(beta)
    y = ca & (np.abs(Le - np.where(anc, beta, np.inf)) < tol)
    X = F[:We][ok[:We]]
    t = y[ok[:We]]
    tk['train'] = (X, t)
    for e in extra:
        X = np.concatenate([X, e[0]])
        t = np.concatenate([t, e[1]])
    keep = [j for j, n in enumerate(NAMES) if n not in drop]
    P = np.zeros(L.shape)
    tk['model'] = None
    if learnt and t.sum() >= 10 and (~t).sum() >= 10:
        m = tk['model'] = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.06,
            max_leaf_nodes=12,
            min_samples_leaf=15,
            l2_regularization=2.0,
            random_state=seed,
        ).fit(X[:, keep], t)
        P[ok] = m.predict_proba(F[ok][:, keep])[:, 1]
    else:
        P[ok] = t.mean() if len(t) else 0.5
    P[~ad] = 0.0
    tk['ad'] = ad
    if only is not None:
        P[:, ~only] = 0.0
        anc = anc & only  # studies with fewer anchor sensors
    if windows is not None:
        P[~windows] = 0.0  # studies with seasons that bring no fixed point
    sb = np.nanstd(beta[anc]) if anc.sum() > 2 else tol
    return (
        P,
        np.where(anc, beta, np.nanmedian(beta) if anc.any() else c),
        np.where(anc, vb, sb**2 + (tol / 3) ** 2),
        anc,
    )


# ================================================================ 4. network vote
@njit(cache=True)
def _vote(z, p, own, mu, s2, lam, grid):
    """Log-likelihood of every common shift: each sensor adds the log mixture of its own stalls (plateau at the shifted level, or clutter)."""
    G = len(grid)
    out = np.zeros(G)
    M = len(z)
    for g in range(G):
        k = 0
        while k < M:
            i = own[k]
            a = 0.0
            c = 0
            q = 0.0
            sd = np.sqrt(2 * np.pi * s2[i])
            while k < M and own[k] == i:
                a += p[k] * np.exp(-0.5 * (z[k] - mu[i] - grid[g]) ** 2 / s2[i]) / sd
                q += p[k]
                c += 1
                k += 1
            out[g] += np.log(a / c + (1 - q / c) * lam[i])
    return out


# ================================================================ 5. tracker
class Tracker:
    """State (g, d_1..d_N) per 10-day block. Block levels share a network-wide error (the same weather) besides their own."""

    def __init__(
        s,
        tk,
        P,
        beta,
        vb,
        D,
        shared=True,
        vote=True,
        soft=True,
        smooth=True,
        learn=True,
        iters=12,
        prior=4.0,
        jump=1e-3,
        q0=(1.0, 0.3),
        weather=True,
        relock=True,
        own=None,
    ):
        L = s.L = tk['L']
        s.P, s.beta, s.vb = np.clip(P, 1e-4, 1 - 1e-3), beta.copy(), vb
        s.N = L.shape[1]
        s.bw = D['block'] // D['win']
        s.nb = int(np.ceil(L.shape[0] / s.bw))
        s.e0 = D['E0'] // D['block']
        s.rt = D['r_tok'] ** 2
        u = s.u = D['r_lvl'] ** 2
        s.rl, s.rc = u, 0.0
        s.shared, s.soft, s.smooth, s.learn, s.iters, s.prior, s.vote, s.jump, s.weather, s.relock = (
            shared,
            soft,
            smooth,
            learn,
            iters,
            prior,
            vote and shared,
            jump,
            weather,
            relock,
        )
        z = np.where(tk['ok'], L, np.nan)
        rg = np.nanquantile(z, 0.95, 0) - np.nanquantile(z, 0.05, 0)
        s.lam = 1 / np.maximum(np.where(np.isfinite(rg), rg, np.nanmedian(rg)), 20 * D['r_tok'])
        s.q = np.array([q0[0] * u, (q0[1] if shared else 1.0) * u])
        s.q0 = s.q.copy()
        s.n = s.N + 1
        s.H = np.c_[np.full(s.N, float(shared)), np.eye(s.N)]
        g = D['r_lvl'] / 1.5
        k = int(D['span'] / g)
        s.grid = np.arange(-k, k + 1) * g
        s.jumps = {}
        s.votes = {}
        s.quorum = 3
        s.lost = {}
        s.relocks = []
        s.own = np.ones(s.N, bool) if own is None else own
        s.T = [
            [
                np.arange(b * s.bw, min((b + 1) * s.bw, L.shape[0]))[
                    s.P[b * s.bw : (b + 1) * s.bw, i] > 1.01e-4
                ]
                for i in range(s.N)
            ]
            for b in range(s.nb)
        ]

    def assign(s, b, mu, v, Mz, Mr):
        """Responsibility of the plateau for every stall, then one level per sensor and block."""
        for i in range(s.N):
            ix = s.T[b][i]
            Mz[b, i] = np.nan
            Mr[b, i] = np.inf
            if not len(ix):
                continue
            z = s.L[ix, i] - s.beta[i]
            p = s.P[ix, i]
            S = v[i] + s.rl + s.rc + s.rt + s.vb[i]
            a = p * np.exp(-0.5 * (z - mu[i]) ** 2 / S) / np.sqrt(2 * np.pi * S)
            w = (
                a / (a + (1 - p) * s.lam[i])
                if s.soft
                else ((np.abs(z - mu[i]) < 3 * np.sqrt(S)) & (p > 0.5)).astype(float)
            )
            s.w[ix, i] = w
            W = w.sum()
            if W > 0.5:
                Mz[b, i] = (w * z).sum() / W
                Mr[b, i] = s.rl + s.rt / W + s.vb[i]

    def shift(s, b, m, P):
        """Network vote before any stall is assigned: true plateaus agree on one common shift, ordinary stalls do not."""
        z, p, o = [], [], []
        for i in range(s.N):
            ix = s.T[b][i]
            if len(ix):
                z.append(s.L[ix, i] - s.beta[i])
                p.append(s.P[ix, i])
                o.append(np.full(len(ix), i))
        if not z:
            return m, P
        mu = s.H @ m
        s2 = np.diag(P)[1:] + s.rl + s.rt + s.vb
        v = P[0, 0] + s.rl + s.rc
        f = _vote(np.concatenate(z), np.concatenate(p), np.concatenate(o), mu, s2, s.lam, s.grid)
        post = f + np.logaddexp(
            np.log(1 - s.jump) - 0.5 * s.grid**2 / v - 0.5 * np.log(2 * np.pi * v),
            np.log(s.jump / (s.grid[-1] - s.grid[0])),
        )
        d = s.grid[post.argmax()]
        s.votes[b] = f
        if (
            d**2 > 9 * v
            and sum(
                np.any((q > 0.5) & (np.abs(a - mu[i[0]] - d) < 3 * np.sqrt(s2[i[0]])))
                for a, q, i in zip(z, p, o)
            )
            >= s.quorum
        ):
            P = P.copy()
            P[0, 0] += d**2
            m = m.copy()
            m[0] += d
            s.jumps[b] = d**2
        return m, P

    def reacquire(s, b, m, P, Mz, Mr):
        """One sensor may leave the network for good. Two blocks in a row of confident stalls that agree with each other but not with
        the track reopen that sensor's own drift (track re-initiation)."""
        mu = s.H @ m
        for i in range(s.N):
            ix = s.T[b][i]
            if np.isfinite(Mz[b, i]) or not len(ix) or not s.own[i]:
                continue  # only a sensor whose plateau was seen while calibrated
            z = s.L[ix, i] - s.beta[i]
            k = s.P[ix, i] > 0.9
            if k.sum() < 3:
                continue
            l = np.median(z[k])
            q = s.lost.get(i)
            s.lost[i] = (b, l)
            if q and 0 < b - q[0] <= 3 and abs(l - q[1]) < 4 * np.sqrt(s.rl + s.rt):
                P = P.copy()
                P[1 + i, 1 + i] += (l - mu[i]) ** 2
                s.relocks.append((b, i, l - mu[i]))
                v = np.einsum('ij,jk,ik->i', s.H, P, s.H)
                keep = [(j, Mz[b, j], Mr[b, j]) for j in range(s.N) if j != i]
                s.assign(b, mu, v, Mz, Mr)
                for j, a, r in keep:
                    Mz[b, j], Mr[b, j] = a, r
        return P

    def pass_(s, Mz, Mr, first=False):
        n, H0 = s.n, s.H
        m = np.zeros(n)
        P = np.eye(n) * 1e-8
        Q = np.r_[s.q[0] if s.shared else 0.0, np.full(s.N, s.q[1])] + 1e-12
        mf = np.zeros((s.nb, n))
        Pf = np.zeros((s.nb, n, n))
        mp = mf.copy()
        Pp = Pf.copy()
        ix = np.arange(n)
        for b in range(s.nb):
            if b >= s.e0:
                P = P.copy()
                P[ix, ix] += Q
                if first and s.vote:
                    m, P = s.shift(b, m, P)
            mp[b], Pp[b] = m, P
            if first:
                s.assign(b, H0 @ m, np.einsum('ij,jk,ik->i', H0, P, H0), Mz, Mr)
            if first and s.relock and b >= s.e0:
                P = s.reacquire(b, m, P, Mz, Mr)
            u = np.where(np.isfinite(Mz[b]))[0]
            if len(u):
                H = H0[u]
                HP = H @ P
                S = HP @ H.T + np.diag(Mr[b, u]) + s.rc
                K = np.linalg.solve(S, HP).T
                m = m + K @ (Mz[b, u] - H @ m)
                P = P - K @ HP
                P = (P + P.T) / 2
            mf[b], Pf[b] = m, P
        if not s.smooth:
            return mf, Pf, None
        ms, Ps = mf.copy(), Pf.copy()
        X = np.zeros_like(Pf)
        for b in range(s.nb - 2, -1, -1):
            J = np.linalg.solve(Pp[b + 1] + 1e-13 * np.eye(n), Pf[b]).T
            ms[b] = mf[b] + J @ (ms[b + 1] - mp[b + 1])
            Ps[b] = Pf[b] + J @ (Ps[b + 1] - Pp[b + 1]) @ J.T
            X[b + 1] = Ps[b + 1] @ J.T
        return ms, Ps, X

    def relearn(s, m, P, X, Mz):
        """Closed-form updates: drift rates from the smoothed path, plateau levels and level errors from the calibrated epoch."""
        z = Mz[: s.e0]
        k = np.isfinite(z).sum(0) >= 2
        s.beta[k] += np.nanmean(z[:, k], 0)
        E = z[:, k] - np.nanmean(z[:, k], 0)
        c = np.isfinite(E).sum(1)
        E = E[c >= 3]
        c = c[c >= 3]
        if len(c) >= 3 and s.weather:
            bm = np.nanmean(E, 1)
            w = np.nansum((E - bm[:, None]) ** 2)
            n_ = (c - 1).sum()
            rl = w / max(n_, 1)
            s.rl = max(s.u, rl)
            s.rc = max(
                0.0, ((bm**2).sum() - (rl / c).sum()) / len(c)
            )  # one calibrated year cannot show year-to-year error, hence the floor u
        if X is None:
            return
        a, b = slice(s.e0, s.nb - 1), slice(s.e0 + 1, s.nb)
        E = (m[b] - m[a]) ** 2 + np.einsum('bii->bi', P[b] + P[a] - 2 * X[b])
        k = np.isfinite(Mz[s.e0 :]).any(0)
        pr = s.prior
        s.q = np.array(
            [
                (E[:, 0].sum() + pr * s.q0[0]) / (len(E) + pr),
                (E[:, 1:][:, k].sum() + pr * s.q0[1]) / (len(E) * k.sum() + pr),
            ]
        )

    def fit(s):
        Mz = np.full((s.nb, s.N), np.nan)
        Mr = np.full((s.nb, s.N), np.inf)
        s.w = np.zeros(s.P.shape)
        m, P, X = s.pass_(Mz, Mr, first=True)
        s.trace = [tuple(s.q)]
        if not s.smooth and s.learn:
            s.relearn(m, P, None, Mz)
            m, P, X = s.pass_(Mz, Mr, first=True)
        for it in range(s.iters if s.smooth else 0):
            if s.learn:
                s.relearn(m, P, X, Mz)
            mu = m @ s.H.T
            v = np.einsum('ij,bjk,ik->bi', s.H, P, s.H)
            for b in range(s.nb):
                s.assign(b, mu[b], v[b], Mz, Mr)
            m, P, X = s.pass_(Mz, Mr)
            s.trace.append(tuple(s.q))
        s.Mz, s.Mr, s.m, s.Pm = Mz, Mr, m, P
        return m @ s.H.T, np.sqrt(np.maximum(np.einsum('ij,bjk,ik->bi', s.H, P, s.H), 0))


def track(Y, D, seed=0, rec={}, **kw):
    """Readings in; drift and its standard deviation per 10-day block out."""
    tk = stalls(Y, D)
    P, beta, vb, anc = recognise(tk, D, seed, **rec)
    tr = Tracker(tk, P, beta, vb, D, own=anc, **kw)
    S, sd = tr.fit()
    tr.anc, tr.tk = anc, tk
    return S, sd, tr


def up(S, T, block):  # block centres -> hours
    c = np.arange(len(S)) * block + block / 2
    t = np.arange(T)
    return np.stack([np.interp(t, c, S[:, j]) for j in range(S.shape[1])], 1)
