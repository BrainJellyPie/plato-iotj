"""Comparison methods. Every method maps readings Y [T,N] to a drift estimate per 10-day block [nb,N] using the calibrated epoch only.

Relative and learned methods get one extra advantage: a shrinkage factor in [0,1] chosen on the calibrated epoch, so a method
that mistakes the seasons for drift can fall back towards leaving the data alone.
"""

import hashlib, os, pickle, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import Ridge
import networks

warnings.filterwarnings('ignore')
torch.set_num_threads(1)


def _win(A, ep, w):
    return np.stack([np.nanmean(A[max(0, e - w // 2) : min(len(A), e + w // 2)], 0) for e in ep])


def _fill(Y):
    return pd.DataFrame(Y).interpolate(limit_direction='both').values


def _ref(S, ce):
    S = np.where(np.isfinite(S), S, np.nan)
    S = pd.DataFrame(S).interpolate(limit_direction='both').fillna(0).values
    S = S - S[ce].mean(0)
    S[ce] = 0
    return S


def _rw(Z, r, q):  # scalar random walk smoother per column
    nb, N = Z.shape
    out = np.zeros_like(Z)
    for j in range(N):
        m, p = 0.0, 1e-9
        M = np.zeros(nb)
        P = M.copy()
        Pp = M.copy()
        for b in range(nb):
            pp = p + q
            Pp[b] = pp
            if np.isfinite(Z[b, j]):
                k = pp / (pp + r)
                m += k * (Z[b, j] - m)
                p = (1 - k) * pp
            else:
                p = pp
            M[b], P[b] = m, p
        s = M[-1]
        out[-1, j] = s
        for b in range(nb - 2, -1, -1):
            s = M[b] + P[b] / Pp[b + 1] * (s - M[b])
            out[b, j] = s
    return out


# ------------------------------------------------------------------ relative methods
def consensus(Y, E0, ep, D, W=720, **k):
    ce = ep < E0
    M = _win(Y, ep, W)
    base = np.nanmean(M[ce], 0)
    net = np.nanmean(Y - base, 1, keepdims=True)
    return _ref(_win(Y - net, ep, W), ce)


def subspace(Y, E0, ep, D, W=720, r=5, **k):
    F = _fill(Y)
    mu = F[:E0].mean(0)
    V = np.linalg.svd(F[:E0:3] - mu, full_matrices=False)[2][: min(r, F.shape[1] - 2)]
    R = F - mu
    return _ref(_win(R - R @ V.T @ V, ep, W), ep < E0)


def sbl(Y, E0, ep, D, W=720, r=5, **k):
    """Drift as a sparse Bayesian signal seen through the complement of the signal subspace."""
    F = _fill(Y)
    N = F.shape[1]
    mu = F[:E0].mean(0)
    V = np.linalg.svd(F[:E0:3] - mu, full_matrices=False)[2]
    U = V[min(r, N - 2) :]
    Z = _win((F - mu) @ U.T, ep, W)
    s2 = np.var(((F[:E0] - mu) @ U.T), 0).mean() / 30 + 1e-6
    O = np.zeros((len(ep), N))
    for b in range(len(ep)):
        a = np.ones(N) / (np.mean(Z[b] ** 2) + 1e-6)
        for _ in range(25):
            S = np.linalg.inv(U.T @ U / s2 + np.diag(a))
            m = S @ U.T @ Z[b] / s2
            a = np.clip((1 - a * np.diag(S)) / (m**2 + 1e-9), 1 / (4 * np.max(Z[b] ** 2) + 1e-6), 1e9)
        O[b] = m
    return _ref(O, ep < E0)


def neighbour(Y, E0, ep, D, W=720, **k):
    F = _fill(Y)
    N = F.shape[1]
    G = np.zeros_like(F)
    lam = 1.0 if D['kind'] == 'soil' else 100.0
    for j in range(N):
        o = [q for q in range(N) if q != j]
        G[:, j] = F[:, j] - Ridge(lam).fit(F[:E0:3][:, o], F[:E0:3][:, j]).predict(F[:, o])
    Z = _win(G, ep, W)
    ce = ep < E0
    r = np.var(Z[ce], 0).mean() + 1e-6
    return _ref(_rw(Z - Z[ce].mean(0), r, r / 10), ce)


def homogenise(Y, E0, ep, D, W=720, **k):
    """Relative homogeneity detrending: each sensor against the mean of its best correlated peers, same season of the calibrated year removed, smooth trend kept."""
    F = _fill(Y)
    N = F.shape[1]
    C = np.corrcoef(F[:E0:6].T)
    M = _win(F, ep, W)
    ce = ep < E0
    L = int(round(365 * 24 / (ep[1] - ep[0])))
    O = np.zeros_like(M)
    for j in range(N):
        o = np.argsort(-np.where(np.arange(N) == j, -9, C[j]))[: min(8, N - 1)]
        d = M[:, j] - M[:, o].mean(1)
        c = d[ce]
        c = c[np.arange(len(d)) % len(c)] if len(c) < L else c[np.arange(len(d)) % L]
        O[:, j] = pd.Series(d - c).rolling(L // 2, center=True, min_periods=3).mean()
    return _ref(O, ce)


def seasonal(Y, E0, ep, D, W=720, **k):
    M = _win(Y, ep, W)
    L = int(round(365 * 24 / (ep[1] - ep[0])))
    O = np.zeros_like(M)
    for i in range(len(ep)):
        if i >= L:
            O[i] = O[i - L] + np.nan_to_num(M[i] - M[i - L])
    return _ref(O, ep < E0)


# ------------------------------------------------------------------ fixed-point rules applied to one sensor at a time
def percentile_rule(Y, E0, ep, D, W=1440, q=0.99, **k):
    """Self-calibration by an extreme value of the window (the logic of automatic baseline correction)."""
    U = []
    for e in ep:
        Z = Y[max(0, e - W // 2) : e + W // 2]
        U.append(np.nanquantile(np.where(np.isfinite(Z).sum(0) < 50, np.nan, Z), q, axis=0))
    return _ref(np.stack(U), ep < E0)


def _stall(Y, D):
    d = pd.DataFrame(Y).diff().abs().values
    w = 24 if D['kind'] == 'soil' else 6
    th = 0.03 if D['kind'] == 'soil' else 0.8
    return (pd.DataFrame(d < th).rolling(w, center=True).sum() >= w - 1).values


def _interp(Z, ep, ce):  # straight lines between the dated corrections of each sensor
    Z = Z.copy()
    Z[ce] = 0
    return pd.DataFrame(Z).interpolate(limit_direction='both').values


def zero_curtain(Y, E0, ep, D, **k):
    """Per-sensor zero-curtain correction (Luethi and Phillips 2016), automated: densest stall level of each freeze-up season, lines in between.
    In air the same rule uses the densest stall level in the wettest fifth of each two-month window."""
    T, N = Y.shape
    st = _stall(Y, D)
    ce = ep < E0
    O = np.full((len(ep), N), np.nan)
    t = pd.DatetimeIndex(D['t'])
    bw = 0.04 if D['kind'] == 'soil' else 1.0

    def mode(z):
        g = np.arange(z.min(), z.max() + bw, bw / 2)
        h = np.exp(-0.5 * ((g[:, None] - z[:: max(1, len(z) // 400)]) / bw) ** 2).sum(1)
        return g[h.argmax()]

    if D['kind'] == 'soil':
        S = [(t >= f'{y}-09-01') & (t <= f'{y}-12-20') for y in sorted(set(t.year))]
    else:
        S = [np.abs(np.arange(T) - e) < 720 for e in ep[::6]]
    for j in range(N):
        b0 = None
        y = Y[:, j]
        for s in S:
            z = y[s & st[:, j] & np.isfinite(y)]
            if D['kind'] == 'soil':
                z = z[np.abs(z) < 3.0]
            elif len(z):
                z = z[z > np.nanquantile(y[s], 0.8)]
            if len(z) < 24:
                continue
            m = mode(z)
            c = np.where(s & st[:, j])[0].mean()
            if c < E0:
                if D['kind'] == 'soil' and np.abs(m - D['c']) > D['near']:
                    break
                b0 = m if b0 is None else b0
                continue
            if b0 is None:
                break
            O[np.abs(ep - c).argmin(), j] = m - b0
    return np.nan_to_num(_interp(O, ep, ce))


def expert(Y, E0, ep, D, X=None, tol=None, **k):
    """Plateaus picked by looking at the record without added drift; tells which sensors meet a fixed point (see common.reach)."""
    T, N = Y.shape
    st = _stall(Y, D)
    ce = ep < E0
    O = np.full((len(ep), N), np.nan)
    bl = ep[1] - ep[0]
    for j in range(N):
        z = X[:E0, j][st[:E0, j] & (np.abs(X[:E0, j] - D['c']) < D['near'])]
        if len(z) < 24 or (D['kind'] == 'soil' and np.nanmax(X[:E0, j]) < D['c'] + 0.3):
            continue
        b0 = np.median(z)
        ok = st[:, j] & (np.abs(X[:, j] - b0) < D['tol'])
        for i, e in enumerate(ep):
            q = ok[max(0, e - bl // 2) : e + bl // 2]
            if q.sum() >= 12:
                O[i, j] = np.nanmedian(Y[max(0, e - bl // 2) : e + bl // 2, j][q]) - b0
    return np.nan_to_num(_interp(O, ep, ce))


# ------------------------------------------------------------------ learned blind calibrators
class PRNet(nn.Module):
    def __init__(s, N, L, w=24):
        super().__init__()
        s.c = nn.Sequential(
            nn.Conv2d(1, w, (1, 5), padding=(0, 2)), nn.ReLU(), nn.Conv2d(w, w, (N, 1)), nn.ReLU()
        )
        s.r = nn.Conv1d(w, w, 3, padding=1)
        s.o = nn.Sequential(nn.Flatten(), nn.Linear(w * L, 128), nn.ReLU(), nn.Linear(128, N))

    def forward(s, x):
        h = s.c(x[:, None])[:, :, 0]
        return s.o(h + torch.relu(s.r(h)))


class STGNN(nn.Module):
    def __init__(s, N, L, w=32):
        super().__init__()
        s.t = nn.Linear(L, w)
        s.A = nn.Parameter(torch.randn(N, N) * 0.01)
        s.g = nn.ModuleList([nn.Linear(2 * w, w) for _ in (0, 1)])
        s.o = nn.Linear(w, 1)

    def forward(s, x):
        h = torch.relu(s.t(x))
        A = torch.softmax(s.A, 1)
        for g in s.g:
            h = h + torch.relu(g(torch.cat([h, A @ h], -1)))
        return s.o(h)[..., 0]


class ITrans(nn.Module):
    def __init__(s, N, L, w=32):
        super().__init__()
        s.e = nn.Linear(L, w)
        s.p = nn.Parameter(torch.randn(N, w) * 0.02)
        s.l = nn.TransformerEncoder(nn.TransformerEncoderLayer(w, 4, 64, 0.1, batch_first=True), 2)
        s.o = nn.Linear(w, 1)

    def forward(s, x):
        return s.o(s.l(s.e(x) + s.p))[..., 0]


class VAE(nn.Module):
    def __init__(s, N, w=64, k=6):
        super().__init__()
        s.e = nn.Sequential(nn.Linear(N, w), nn.ReLU())
        s.m = nn.Linear(w, k)
        s.v = nn.Linear(w, k)
        s.d = nn.Sequential(nn.Linear(k, w), nn.ReLU(), nn.Linear(w, N))

    def forward(s, x):
        h = s.e(x)
        m, v = s.m(h), s.v(h).clamp(-6, 3)
        return s.d(m + torch.exp(v / 2) * torch.randn_like(m) * s.training), m, v


class _Disk(dict):
    """Trained neural networks and shrinkage factors are kept on disk, so that every experiment uses the same ones."""

    d = os.path.join(networks.C, 'trained')
    os.makedirs(d, exist_ok=True)

    def f(s, k):
        return os.path.join(
            s.d,
            hashlib.md5(
                repr([getattr(q, '__qualname__', q) if callable(q) else q for q in k]).encode()
            ).hexdigest()
            + '.pkl',
        )

    def __contains__(s, k):
        if dict.__contains__(s, k):
            return True
        if os.path.exists(s.f(k)):
            dict.__setitem__(s, k, pickle.load(open(s.f(k), 'rb')))
            return True
        return False

    def __setitem__(s, k, v):
        dict.__setitem__(s, k, v)
        t = s.f(k) + str(os.getpid())
        pickle.dump(v, open(t, 'wb'))
        os.replace(t, s.f(k))


CACHE = _Disk()


def _prep(Y, E0):
    F = _fill(Y)
    N = F.shape[1]
    Dm = F[: len(F) // 24 * 24].reshape(-1, 24, N).mean(1)
    mu = F[:E0].mean(0)
    sd = F[:E0].std(0) + 1e-6
    return torch.tensor((Dm - mu) / sd, dtype=torch.float32), sd, N


def _net(cls):
    def f(Y, E0, ep, D, amp=(1.5, 0.5), seed=0, steps=1200, L=30, **k):
        """Supervised on the calibrated epoch: known drifts are injected and regressed from the last 30 daily means."""
        Z, sd, N = _prep(Y, E0)
        e0 = E0 // 24
        nd = len(Z)
        s_ = torch.tensor(sd, dtype=torch.float32)
        lim = (
            torch.tensor((100.0 - _fill(Y)[:E0].mean(0)) / sd, dtype=torch.float32)[None, :, None]
            if D['kind'] == 'air'
            else None
        )
        key = (cls.__name__, D['name'], E0, N, len(Y), seed, steps, tuple(amp), D.get('tag'))
        if key not in CACHE:
            torch.manual_seed(seed)
            m = cls(N, L)
            o = torch.optim.Adam(m.parameters(), 2e-3)
            for _ in range(steps):
                i = torch.randint(L, e0, (64,))
                x = torch.stack([Z[q - L : q].T for q in i])
                d = (
                    (torch.rand(64, 1) * 2 - 1) * amp[0] * 1.2 + (torch.rand(64, N) * 2 - 1) * amp[1] * 1.2
                ) / s_
                x_ = x + d[:, :, None]
                x_ = torch.minimum(x_, lim) if lim is not None else x_
                l = ((m(x_) - d) ** 2).mean()
                o.zero_grad()
                l.backward()
                o.step()
            CACHE[key] = m.eval()
        m = CACHE[key]
        a = np.clip(ep // 24 + 15 - L, 0, nd - L)
        with torch.no_grad():
            p = (
                torch.cat(
                    [m(torch.stack([Z[q : q + L].T for q in a[b : b + 64]])) for b in range(0, len(a), 64)]
                ).numpy()
                * sd
            )
        return _ref(p, ep < E0)

    f.__qualname__ = cls.__name__
    return f


def vae(Y, E0, ep, D, seed=0, steps=2000, **k):
    Z, sd, N = _prep(Y, E0)
    e0 = E0 // 24
    key = ('VAE', D['name'], E0, N, len(Y), seed, steps, D.get('tag'))
    if key not in CACHE:
        torch.manual_seed(seed)
        m = VAE(N)
        o = torch.optim.Adam(m.parameters(), 2e-3)
        for _ in range(steps):
            x = Z[torch.randint(0, e0, (64,))]
            r, a, v = m(x)
            l = ((r - x) ** 2).sum(1).mean() - 0.05 * (1 + v - a * a - v.exp()).sum(1).mean()
            o.zero_grad()
            l.backward()
            o.step()
        CACHE[key] = m.eval()
    with torch.no_grad():
        r = CACHE[key](Z)[0].numpy()
    g = (Z.numpy() - r) * sd
    return _ref(np.stack([g[max(0, e // 24 - 15) : e // 24 + 15].mean(0) for e in ep]), ep < E0)


RELATIVE = {
    'Consensus': consensus,
    'Subspace': subspace,
    'Subspace SBL': sbl,
    'Neighbor Kalman': neighbour,
    'Homogenization': homogenise,
    'Seasonal matching': seasonal,
    'PRNet': _net(PRNet),
    'VAE': vae,
    'STGNN': _net(STGNN),
    'iTransformer': _net(ITrans),
}


def shrinkage(f, Y, D, amp, seed=0, n=3):
    """Best multiplier in [0,1] on the calibrated epoch: its first half plays the calibrated part, known drift is injected into the second."""
    E0 = D['E0']
    key = ('shrinkage', f, D['name'], E0, Y.shape, seed, tuple(amp), D.get('tag'))
    if key in CACHE:
        return CACHE[key]
    X = Y[:E0]
    T, N = X.shape
    h = E0 // 2
    ep = np.arange(0, T, D['block']) + D['block'] // 2
    ep = np.minimum(ep, T - 1)
    a = b = 0.0
    for q in range(n):
        B = networks.drift(T, N, h, amp[0], amp[1], 5000 + 10 * seed + q)[0]
        S = f(
            np.where(np.isfinite(X), np.minimum(X + B, 100.0), np.nan) if D['kind'] == 'air' else X + B,
            h,
            ep,
            {**D, 't': D['t'][:T]},
            amp=amp,
            seed=seed,
            steps=400,
        )
        G = B[ep]
        e = ep >= h
        a += (S[e] * G[e]).sum()
        b += (S[e] ** 2).sum()
    CACHE[key] = float(np.clip(a / b, 0, 1)) if b > 1e-9 else 0.0
    return CACHE[key]


# ------------------------------------------------------------------ threshold rule, second and third version
def _still(Y, D, th):
    """Hours in the middle of a window whose 5-95 % spread stays below th; gaps are allowed as long as three quarters of the usual readings exist."""
    w = 24 if D['kind'] == 'soil' else 6
    d = pd.DataFrame(Y)
    n = d.notna().rolling(w, center=True).sum()
    need = 0.75 * np.nanmedian(n.values[n.values > 0])
    r = d.rolling(w, center=True, min_periods=max(3, int(need)))
    return ((r.quantile(0.95) - r.quantile(0.05)) < th).values & np.isfinite(Y)


def threshold_rule(Y, E0, ep, D, th=None, span=None, dated=False, **k):
    """Densest still level of every freeze-up season (soil) or of the wettest fifth of every two-month window (air), compared with the
    densest still level near the fixed point in the calibrated period; straight lines in between."""
    T, N = Y.shape
    soil = D['kind'] == 'soil'
    th = th or (0.12 if soil else 3.0)
    span = span or (4.0 if soil else 30.0)
    st = _still(Y, D, th)
    ce = ep < E0
    O = np.full((len(ep), N), np.nan)
    t = pd.DatetimeIndex(D['t'])
    bw = 0.04 if soil else 1.0

    def mode(z):
        g = np.arange(z.min(), z.max() + bw, bw / 2)
        return g[np.exp(-0.5 * ((g[:, None] - z[:: max(1, len(z) // 400)]) / bw) ** 2).sum(1).argmax()]

    S = (
        [(t >= f'{y}-09-01') & (t <= f'{y}-12-20') for y in sorted(set(t.year))]
        if soil
        else [np.abs(np.arange(T) - e) < 720 for e in ep[::6]]
    )
    h = np.arange(T)
    for j in range(N):
        y = Y[:, j]
        a = []
        for s in S:
            q = s & st[:, j]
            if not soil and np.isfinite(y[s]).any():
                q = q & (y > np.nanquantile(y[s], 0.8))
            z0 = q & (h < E0) & (np.abs(y - D['c']) < D['near'])
            a.append((q, z0))
        c0 = [y[z0] for _, z0 in a if z0.sum() >= 24]
        if not c0:
            continue
        b0 = mode(np.concatenate(c0))
        for q, _ in a:
            z = q & (h >= E0) & (np.abs(y - D['c']) < span)
            if z.sum() >= 24:
                O[np.abs(ep - h[z].mean()).argmin(), j] = mode(y[z]) - b0
    if dated:
        return O
    return np.nan_to_num(_interp(O, ep, ce))


VERSIONS = ('first', 'second', 'third')


def rule(Y, E0, ep, D, version='first', mean=False):
    """Threshold rule (T) in one of its three versions; with mean=True every uncorrected sensor takes the mean correction (T+M)."""
    if version == 'first':
        Z = zero_curtain(Y, E0, ep, D)
    else:
        th = dict(second=(0.03, 1.0), third=(0.12, 3.0))[version][D['kind'] == 'air']
        Z = threshold_rule(Y, E0, ep, D, th=th)
    return with_mean(Z) if mean else Z


def with_mean(Z):
    u = np.abs(Z).sum(0) > 0
    F = Z.copy()
    F[:, ~u] = Z[:, u].mean(1, keepdims=True) if u.any() else 0.0
    return F
