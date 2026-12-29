"""Real drift, Bayelva 1998 to 2011: agreement with the marks of the station engineers and with neighboring thermometers.

usage: python run_bayelva_experiments.py
"""

from sklearn.metrics import roc_auc_score
from common import *

D = networks.bayelva_real()
X, E0, ep = D['X'], D['E0'], epochs(D)
N, e0 = X.shape[1], E0 // 240
S, sd, tr = plato.track(X, D)
M = {'No correction': np.zeros_like(S), 'PLATO': S, 'Percentile rule': bl.percentile_rule(X, E0, ep, D)}
M.update({'T+M|' + v: bl.rule(X, E0, ep, D, v, mean=True) for v in bl.VERSIONS})
M.update(blind(X, D, shrunk=False))
out = {}

# ---- detection of the marked data by the size of the estimated drift
mark = blocks(D['flag'].astype(float)) > 0.5
use = (blocks(np.isfinite(X).astype(float)) > 0.3) & (np.arange(len(ep))[:, None] >= e0)
r = np.random.default_rng(0)
draws = [r.integers(0, N, N) for _ in range(2000)]
for n, Z in M.items():
    if n == 'No correction':
        continue
    z = np.nan_to_num(np.abs(Z))
    v = []
    for j in draws:
        y = mark[:, j][use[:, j]]
        if y.any() and not y.all():
            v.append(roc_auc_score(y, z[:, j][use[:, j]]))
    out.setdefault('detection', {})[n] = [
        float(roc_auc_score(mark[use], z[use])),
        *(float(np.quantile(v, q)) for q in (0.025, 0.975)),
    ]

# ---- offset from unmarked thermometers of similar depth in seasons without a fixed point
L = 36.525
A = blocks(X)
marked = D['flag'].any(0)
near = [
    np.where(~marked & (np.abs(D['depth'] - D['depth'][j]) <= 15) & (np.arange(N) != j))[0] for j in range(N)
]
ref = np.full(A.shape, np.nan)
for j in range(N):
    if len(near[j]) == 0:
        continue
    p = np.nanmean(A[:, near[j]], 1)
    d = A[:, j] - p
    for b in range(e0, len(A)):
        if not np.isfinite(d[b]) or abs(p[b]) < 1.0:
            continue
        q = [
            c
            for c in range(e0)
            if abs((b - c + L / 2) % L - L / 2) <= 2.5 and np.isfinite(d[c]) and abs(p[c]) >= 1.0
        ]
        if q:
            ref[b, j] = d[b] - np.mean(d[q])
estimate = lambda Z: np.stack([Z[:, j] - (Z[:, near[j]].mean(1) if len(near[j]) else 0) for j in range(N)], 1)
groups = {'marked': marked, 'without 19 cm': marked & (D['depth'] != 19), 'unmarked': ~marked}
for n, Z in M.items():
    E = ref - estimate(Z)
    out.setdefault('neighbors', {})[n] = {g: rms(E[np.isfinite(ref) & u[None]]) for g, u in groups.items()}
save('bayelva', out)
np.savez_compressed(
    os.path.join(OUT, 'bayelva_estimates.npz'),
    S=S,
    flag=mark,
    ref=ref,
    est=np.where(np.isfinite(ref), estimate(S), np.nan),
    depth=D['depth'],
    e0=e0,
)
for n in M:
    print(
        n,
        'area under the ROC curve',
        np.round(out['detection'].get(n, []), 3),
        'offset',
        {g: round(v, 2) for g, v in out['neighbors'][n].items()},
        flush=True,
    )
