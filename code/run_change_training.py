"""Neural networks that are also shown real changes during training, with the correct answer zero.

usage: python run_change_training.py [network ...]
"""

import torch
from common import *
from run_change_experiments import altered, compare, levels


def train(cls, D, a, seed, steps=1200, L=30):
    Y, E0, amp = D['X'], D['E0'], standard(D)
    sd = bl._prep(Y, E0)[1]
    N = Y.shape[1]
    F = bl._fill(Y)
    Dm = torch.tensor(F[: E0 // 24 * 24].reshape(-1, 24, N).mean(1), dtype=torch.float32)
    mu = torch.tensor(F[:E0].mean(0), dtype=torch.float32)
    s = torch.tensor(sd, dtype=torch.float32)
    a = torch.tensor(a, dtype=torch.float32)[None, :, None]
    md = (100 - Dm).mean()
    torch.manual_seed(seed)
    m = cls(N, L)
    o = torch.optim.Adam(m.parameters(), 2e-3)
    for _ in range(steps):
        i = torch.randint(L, E0 // 24, (64,))
        x = torch.stack([Dm[q - L : q].T for q in i])
        g = (torch.rand(64, 1) * 2 - 1) * amp[0] * 1.2
        d = g + (torch.rand(64, N) * 2 - 1) * amp[1] * 1.2
        d[32:] = 0.0  # the second half of the batch holds real changes
        y = x + d[:, :, None]
        h = g[32:, :, None]
        if D['kind'] == 'soil':
            z = x[32:] + h * torch.clamp((x[32:] - a).abs(), max=1.0)
            y[32:] = torch.where(torch.sign(z - a) != torch.sign(x[32:] - a), a.expand_as(z), z)
        else:
            y[32:] = 100 - (100 - x[32:]) * (1 - h / md)
            y = torch.clamp(y, max=100.0)
        l = ((m((y - mu[None, :, None]) / s[None, :, None]) - d / s) ** 2).mean()
        o.zero_grad()
        l.backward()
        o.step()
    return m.eval()


def use(m, Y, D, L=30):
    E0, ep = D['E0'], epochs(D)
    Z, sd, _ = bl._prep(Y, E0)
    a = np.clip(ep // 24 + 15 - L, 0, len(Z) - L)
    with torch.no_grad():
        p = (
            torch.cat(
                [m(torch.stack([Z[q : q + L].T for q in a[b : b + 64]])) for b in range(0, len(a), 64)]
            ).numpy()
            * sd
        )
    return bl._ref(p, ep < E0)


for k in chosen(NETS):
    D = net(k)
    a, ev, out = levels(D), epochs(D) >= D['E0'], {}
    for n, cls in (('PRNet', bl.PRNet), ('STGNN', bl.STGNN), ('iTransformer', bl.ITrans)):
        M = [train(cls, D, a, q) for q in range(2)]
        out[n] = []
        for sd in SEEDS[:6]:
            g = networks.drift(*D['X'].shape, D['E0'], standard(D)[0], 0.0, sd)[1]
            r = {}
            for case in ('drift', 'change'):
                Y, H = altered(D, g, a, case)
                r[case] = compare(use(M[sd % 2], Y, D), H, ev)
            out[n].append(r)
        print(k, n, {c: round(mean([q[c][0] for q in out[n]]), 2) for c in ('drift', 'change')}, flush=True)
    save('changetrain_' + k, out)
