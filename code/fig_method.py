"""Fig. 2: the steps of PLATO, drawn with synthetic example signals."""

from figstyle import *

F_ = 7.5  # smallest type, points
rng = np.random.default_rng(4)
HW, HH = 100 * W, 260
fig = plt.figure(figsize=(HW / 100, HH / 100))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, HW)
ax.set_ylim(0, HH)
ax.axis('off')
SC = [NAVY, STEEL, SAGE, OCHRE, PLUM]  # five example sensors


def T(x, y, s, fs=7.5, c=INK, ha='center', va='center', w='normal', z=30, h=0, **k):
    t = ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight=w, zorder=z, **k)
    return halo(t, h) if h else t


def grad(x0, y0, x1, y1, c0, c1, z, clip=None, vertical=True, a0=1, a1=1):
    g = np.zeros((64, 1, 4))
    q = np.linspace(0, 1, 64)[:, None]
    A, B = np.array(to_rgb(c0)), np.array(to_rgb(c1))
    g[:, 0, :3] = A * (1 - q) + B * q
    g[:, 0, 3] = np.linspace(a0, a1, 64)
    if not vertical:
        g = g.transpose(1, 0, 2)
    im = ax.imshow(
        g, extent=(x0, x1, y0, y1), aspect='auto', origin='lower', zorder=z, interpolation='bilinear'
    )
    if clip is not None:
        im.set_clip_path(clip)
    return im


def card(x, y, w, h, c, n, title, tint=IVORY, z=2, tw=None):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle='round,pad=0,rounding_size=6', fc='white', ec=c, lw=0.9, zorder=z
    )
    ax.add_patch(
        FancyBboxPatch(
            (x + 1.6, y - 2),
            w,
            h,
            boxstyle='round,pad=0,rounding_size=6',
            fc=c,
            ec='none',
            alpha=0.10,
            zorder=z - 0.5,
        )
    )
    ax.add_patch(p)
    q = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=6', fc='none', ec='none', zorder=z)
    ax.add_patch(q)
    grad(x, y, x + w, y + h, lighten(c, 0.975), lighten(c, 0.885), z + 0.1, q)
    ax.add_patch(Circle((x + 9.5, y + h - 9), 6, fc='white', ec=c, lw=1.1, zorder=z + 6))
    T(x + 9.5, y + h - 9.4, n, 7.5, c, w='bold')
    T(
        x + 18.5,
        y + h - 9,
        title,
        8.3,
        INK,
        'left',
        w='semibold',
        bbox=dict(fc=lighten(c, 0.892), ec='none', pad=0.6) if n == '3' else None,
    )


def bez(p0, p1, c, lw=0.8, a=1, z=8, k=0.5, ls='-', arrow=False, vert=False, hs=3.2):
    (x0, y0), (x1, y1) = p0, p1
    P = (
        [(x0, y0), (x0, y0 + (y1 - y0) * k), (x1, y1 - (y1 - y0) * k), (x1, y1)]
        if vert
        else [(x0, y0), (x0 + (x1 - x0) * k, y0), (x1 - (x1 - x0) * k, y1), (x1, y1)]
    )
    pa = Path(P, [1, 4, 4, 4])
    if arrow:
        ax.add_patch(
            FancyArrowPatch(
                path=pa,
                arrowstyle=f'-|>,head_length={hs},head_width={hs * .55}',
                color=c,
                lw=lw,
                alpha=a,
                zorder=z,
                ls=ls,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=1,
                joinstyle='miter',
            )
        )
    else:
        ax.add_patch(PathPatch(pa, fc='none', ec=c, lw=lw, alpha=a, zorder=z, ls=ls, capstyle='round'))


def poly(P, c, lw=0.9, a=1, z=8, ls='-', arrow=True, hs=3.4):
    """Orthogonal route with rounded corners."""
    P = np.array(P, float)
    v = [tuple(P[0])]
    cd = [1]
    r = 5
    for i in range(1, len(P) - 1):
        a_, b_ = P[i] - P[i - 1], P[i + 1] - P[i]
        ra = min(r, np.linalg.norm(a_) / 2, np.linalg.norm(b_) / 2)
        v += [
            tuple(P[i] - a_ / np.linalg.norm(a_) * ra),
            tuple(P[i]),
            tuple(P[i] + b_ / np.linalg.norm(b_) * ra),
        ]
        cd += [2, 3, 3]
    v.append(tuple(P[-1]))
    cd.append(2)
    pa = Path(v, cd)
    ax.add_patch(
        FancyArrowPatch(
            path=pa,
            arrowstyle=f'-|>,head_length={hs},head_width={hs * .55}' if arrow else '-',
            color=c,
            lw=lw,
            alpha=a,
            zorder=z,
            ls=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=1,
        )
    )


def node(x, y, r, c, fc=None, lw=0.9, z=14, s=None, fs=6.5, shape='o'):
    f = fc or lighten(c, 0.78)
    if shape == 'o':
        ax.add_patch(Circle((x, y), r, fc=f, ec=c, lw=lw, zorder=z))
        ax.add_patch(
            Circle((x - r * 0.28, y + r * 0.3), r * 0.36, fc='white', ec='none', alpha=0.55, zorder=z + 0.1)
        )
    elif shape == 's':
        ax.add_patch(Rectangle((x - r, y - r), 2 * r, 2 * r, fc=f, ec=c, lw=lw, zorder=z))
    elif shape == 'd':
        ax.add_patch(
            Polygon(
                [(x - r * 1.25, y), (x, y + r * 1.25), (x + r * 1.25, y), (x, y - r * 1.25)],
                fc=f,
                ec=c,
                lw=lw,
                zorder=z,
            )
        )
    if s:
        T(x, y - 0.2, s, fs, INK, z=z + 1)


TOP, BOT = 245, 26
LOW = 4
# ============================================================ field
X0, X1 = 4, 112
fr = FancyBboxPatch(
    (X0, LOW), X1 - X0, TOP - LOW, boxstyle='round,pad=0,rounding_size=6', fc='none', ec='none'
)
ax.add_patch(fr)
gl = 134
grad(X0, gl, X1, TOP, '#EFF4F7', '#CFDDE8', 1, fr)
grad(X0, gl - 34, X1, gl, '#E3CDA0', '#D2B680', 1.2, fr)
grad(X0, LOW, X1, gl - 34, '#E6EFF5', '#B4CDDF', 1.1, fr)
xs = np.linspace(X0, X1, 200)
surf = gl + 3 * np.sin(xs / 13) + 1.5 * np.sin(xs / 5.1)
p = Polygon(np.r_[np.c_[xs, surf], [[X1, gl - 8], [X0, gl - 8]]], fc='#D2B680', ec='none', zorder=1.3)
ax.add_patch(p)
p.set_clip_path(fr)
(l,) = ax.plot(xs, surf, color=MOSS, lw=1.4, zorder=1.6)
l.set_clip_path(fr)
fz = gl - 36 + 4 * np.sin(xs / 17 + 1)
(l,) = ax.plot(xs, fz, color='white', lw=2.2, zorder=1.7)
l.set_clip_path(fr)
(l,) = ax.plot(xs, fz, color=STEEL, lw=0.8, ls=(0, (3, 2)), zorder=1.8)
l.set_clip_path(fr)
for _ in range(58):  # ice lenses
    x, y = rng.uniform(X0 + 6, X1 - 6), rng.uniform(LOW + 5, gl - 46)
    e = Ellipse(
        (x, y),
        rng.uniform(5, 13),
        rng.uniform(1.2, 2.6),
        angle=rng.uniform(-14, 14),
        fc='white',
        ec='#8FB2CB',
        lw=0.35,
        alpha=0.8,
        zorder=1.9,
    )
    ax.add_patch(e)
    e.set_clip_path(fr)
for _ in range(60):
    x, y = rng.uniform(X0 + 4, X1 - 4), rng.uniform(gl - 27, gl - 5)
    ax.plot(x, y, '.', ms=rng.uniform(0.6, 1.8), color='#9A7B45', alpha=0.7, zorder=1.8)
for _ in range(30):  # fog
    x, y = rng.uniform(X0 - 5, X1 + 5), rng.normal(184, 9)
    e = Ellipse(
        (x, y), rng.uniform(26, 62), rng.uniform(5, 11), fc='white', ec='none', alpha=0.20, zorder=2.2
    )
    ax.add_patch(e)
    e.set_clip_path(fr)
for x, y in rng.uniform([X0 + 5, 164], [X1 - 5, 200], (46, 2)):
    ax.plot(x, y, 'o', ms=1.1, mfc='white', mec=STEEL, mew=0.35, zorder=2.4)
ax.add_patch(
    FancyBboxPatch(
        (X0, LOW),
        X1 - X0,
        TOP - LOW,
        boxstyle='round,pad=0,rounding_size=6',
        fc='none',
        ec=SLATE,
        lw=0.9,
        zorder=6,
    )
)
T(X0 + 54, TOP - 9.5, 'Field sensors', 8.3, INK, w='semibold')
P5 = [(24, 193), (66, 206), (91, 179), (36, 110), (76, 75)]  # five sensors: three in air, two in ground
for (x, y), c in zip(P5[:3], SC[:3]):
    yb = np.interp(x, xs, surf)
    ax.plot([x, x], [yb, y], color=INK, lw=1, zorder=2.6)
    ax.plot([x - 4, x, x + 4], [yb, yb + 8, yb], color=INK, lw=0.6, zorder=2.6)
    ax.add_patch(Rectangle((x - 5, y - 13), 10, 2, fc='white', ec=INK, lw=0.4, zorder=2.7))
    ax.add_patch(Rectangle((x - 5, y - 9), 10, 2, fc='white', ec=INK, lw=0.4, zorder=2.7))
for x, ys, c in ((36, (122, 110, 88, 64), SC[3]), (76, (117, 97, 75, 50), SC[4])):
    ax.plot([x, x], [np.interp(x, xs, surf) + 4, ys[-1] - 5], color=INK, lw=1.1, zorder=2.6)
    for y in ys:
        node(x, y, 2.6, c, z=7, lw=0.7)
for (x, y), c in zip(P5, SC):
    node(x, y, 4.6, c, z=9, lw=1.1)
T(X0 + 50, 223.5, 'saturation 100% RH', 7.7, NAVY, h=1.8, w='medium')
T(X0 + 54, 30, 'freezing soil holds', 7.7, NAVY, h=1.8, w='medium')
T(X0 + 54, 19.5, '0 °C', 7.7, NAVY, w='medium', h=1.8)
ax.plot([X0 + 8, X1 - 8], [215.5, 215.5], color=NAVY, lw=0.8, ls=(0, (3, 2)), zorder=5)
# ============================================================ 1 stalls
A0, AW = 124, 122
card(A0, 108, AW, TOP - 108, STEEL, '1', 'Stationary periods')
tt = np.linspace(0, 1, 260)
lanes = [216, 195.5, 175, 154.5, 134]
ST = {}
sh = [
    lambda t: 7 * np.sin(23 * t + 1) + 3 * np.sin(61 * t),
    lambda t: 6.5 * np.sin(19 * t + 2) + 3 * np.sin(47 * t),
    lambda t: 6 * np.sin(27 * t) + 3.2 * np.sin(53 * t + 1),
    lambda t: 8 * np.cos(9.6 * t + 0.3) + 1.5 * np.sin(40 * t),
    lambda t: 8 * np.cos(8.8 * t + 0.9) + 1.1 * np.sin(33 * t),
]
pl = [
    ((0.18, 0.30, 7), (0.62, 0.78, 8)),
    ((0.20, 0.31, 7), (0.60, 0.77, 8)),
    ((0.17, 0.28, 6.5), (0.63, 0.80, 8)),
    ((0.22, 0.40, 0), (0.70, 0.90, 1)),
    ((0.24, 0.43, 0), (0.68, 0.88, 1)),
]
for i, (y0, f, pp) in enumerate(zip(lanes, sh, pl)):
    v = f(tt)
    for a, b, l_ in pp:
        m = (tt > a) & (tt < b)
        w = np.clip(np.minimum((tt - a + 0.03) / 0.03, (b + 0.03 - tt) / 0.03), 0, 1)
        v = v * (1 - w) + l_ * w
    v = 0.86 * np.clip(v, -9, 9)
    x = A0 + 8 + tt * (AW - 16)
    ax.plot(x, y0 + v, color=SC[i], lw=0.95, zorder=9)
    for q, (a, b, l_) in enumerate([(a, b, 0.86 * l_) for a, b, l_ in pp]):
        xa, xb = A0 + 8 + a * (AW - 16), A0 + 8 + b * (AW - 16)
        ax.add_patch(
            FancyBboxPatch(
                (xa - 1, y0 + l_ - 2.8),
                xb - xa + 2,
                5.6,
                boxstyle='round,pad=0,rounding_size=2.8',
                fc=lighten(RED, 0.72),
                ec=RED,
                lw=0.7,
                alpha=0.9,
                zorder=8.5,
            )
        )
        ST[i, q] = ((xa + xb) / 2, y0 + l_, xb)
    x = A0 + 8 + 0.5 * (AW - 16)
    k = i % 2
    o = (0.47, 0.55)[k]
    ax.plot([A0 + 8, A0 + AW - 8], [y0 - 9.4] * 2, color=FOG, lw=0.4, zorder=5)
    bez(P5[i], (A0 + 8, y0 + v[0]), SC[i], 0.9, 0.9, 7, 0.55)
cb = FancyBboxPatch(
    (A0 + 7, 121),
    0.36 * (AW - 16) + 3,
    105,
    boxstyle='round,pad=0,rounding_size=4',
    fc=SAND,
    ec=OCHRE,
    lw=0.6,
    ls=(0, (3, 2)),
    alpha=0.38,
    zorder=4.5,
)
ax.add_patch(cb)
T(A0 + 9, 115, 'calibrated period', F_, '#8A5E14', 'left', h=2.6)
# drift-proof fingerprint
F0, FH = 32, 64
card(A0, F0 - 6, AW, FH + 12, STEEL, '', '')
for pt in [q for q in ax.patches[-1:]]:
    pt.remove()
T(
    A0 + 7,
    F0 + FH - 3,
    'Invariant features',
    7.6,
    INK,
    'left',
    w='semibold',
    bbox=dict(fc=lighten(STEEL, 0.892), ec='none', pad=0.8),
)
rows, cols = 6, 10
M = rng.beta(0.9, 1.1, (rows, cols))
M[:, 1] = 0.92
M[:, 6] = 0.88
M[2:4, 1] = 0.1
M[2:4, 6] = 0.12
gx, gy, cw, ch = A0 + 43.5, F0 - 2, 7.15, 8.9
names = ['spread', 'length', 'slope', 'before', 'after', 'rank']
for r in range(rows):
    T(gx - 2.5, gy + (rows - 1 - r) * ch + ch / 2, names[r], F_, INK, 'right')
    for c in range(cols):
        ax.add_patch(
            FancyBboxPatch(
                (gx + c * cw + 0.5, gy + (rows - 1 - r) * ch + 0.6),
                cw - 1.2,
                ch - 1.4,
                boxstyle='round,pad=0,rounding_size=1.2',
                fc=(BLUES if c not in (1, 6) else REDS)(M[r, c] * 0.75 + 0.05),
                ec='white',
                lw=0.3,
                zorder=9,
            )
        )
for (i, q), c in (((3, 0), 1), ((4, 1), 6), ((2, 0), 3), ((3, 1), 8)):
    sx, sy, _ = ST[i, q]
    bez(
        (sx, lanes[i] + 0.86 * pl[i][q][2] - 3),
        (gx + c * cw + cw / 2 - 0.2, gy + rows * ch + (0.4)),
        RED if c in (1, 6) else SLATE,
        0.7,
        0.75,
        7.8,
        0.5,
        vert=True,
    )
# ============================================================ 2 physics
B0, BW = 258, 120
card(B0, 164, BW, TOP - 164, SAGE, '2', 'Plausibility check')
x = np.linspace(0, 1, 160)
y = np.where(x < 0.28, 26 * (1 - x / 0.28) ** 1.2, 0) + np.where(
    x > 0.62, -26 * ((x - 0.62) / 0.38) ** 0.8, 0
)
y = np.where((x > 0.80) & (x < 0.93), y[np.argmin(np.abs(x - 0.80))], y)
y = np.where(x >= 0.93, y[np.argmin(np.abs(x - 0.80))] - 60 * (x - 0.93), y)
XA, YA, WA = B0 + 8, 205, 47
ax.plot(XA + x * WA, YA + y * 0.72, color=OCHRE, lw=1.1, zorder=9)
ax.add_patch(
    FancyBboxPatch(
        (XA + 0.29 * WA, YA - 2.6),
        0.33 * WA,
        5.2,
        boxstyle='round,pad=0,rounding_size=2.6',
        fc=lighten(RED, 0.72),
        ec=RED,
        lw=0.7,
        zorder=8,
    )
)
T(XA + 0.45 * WA, YA + 9, u'\u2713', 8, RED, family='DejaVu Sans')
xq = XA + 0.865 * WA
yq = YA + y[np.argmin(np.abs(x - 0.85))] * 0.72
ax.add_patch(
    FancyBboxPatch(
        (XA + 0.79 * WA, yq - 2.4),
        0.15 * WA,
        4.8,
        boxstyle='round,pad=0,rounding_size=2.4',
        fc=FOG,
        ec=SLATE,
        lw=0.6,
        zorder=8,
    )
)
T(xq + 1, yq + 8, u'\u00d7', 8.5, SLATE, w='bold')
T(XA + WA / 2 - 1, 179, 'first period', F_)
T(XA + WA / 2 - 1, 169.5, 'after thaw', F_)
XB, WB = B0 + 67, 46
yb = YA + 11
ax.plot([XB, XB + WB], [yb + 2] * 2, color=NAVY, lw=0.9, ls=(0, (2.5, 1.6)), zorder=9)
z_ = 14 * np.sin(x * 17 + 1) * (1 - 0.3 * x) - 12
z_ = np.minimum(z_, 0)
z_ = np.where((x > 0.36) & (x < 0.56), 0, z_)
z_ = np.where((x > 0.74) & (x < 0.88), -17, z_)
ax.plot(XB + x * WB, yb + z_ * 0.86, color=STEEL, lw=1.1, zorder=9)
ax.add_patch(
    FancyBboxPatch(
        (XB + 0.35 * WB, yb - 2.6),
        0.22 * WB,
        5.2,
        boxstyle='round,pad=0,rounding_size=2.6',
        fc=lighten(RED, 0.72),
        ec=RED,
        lw=0.7,
        zorder=8,
    )
)
ax.add_patch(
    FancyBboxPatch(
        (XB + 0.74 * WB, yb - 17.1),
        0.14 * WB,
        4.8,
        boxstyle='round,pad=0,rounding_size=2.4',
        fc=FOG,
        ec=SLATE,
        lw=0.6,
        zorder=8,
    )
)
T(XB + 0.46 * WB, yb + 8, u'\u2713', 8, RED, family='DejaVu Sans')
T(XB + 0.81 * WB, yb - 22.6, u'\u00d7', 8.5, SLATE, w='bold')
T(XB + WB / 2, 179, 'nothing', F_)
T(XB + WB / 2, 169.5, 'is higher', F_)
ax.plot([B0 + 61.5] * 2, [170, 226], color=lighten(SAGE, 0.5), lw=0.6, zorder=5)
# ============================================================ 3 recogniser
card(B0, 26, BW, 131, MOSS, '3', 'Classifier')
leaf = {}


def tree(x, y, w, h, c, seed, d=3):
    r = np.random.default_rng(seed)
    lv = [[(x, y)]]
    for k in range(1, d + 1):
        n = 2**k
        q = [(x - w / 2 + w * (j + 0.5) / n, y - h * k / d) for j in range(n)]
        path = 0
        for j, a in enumerate(q):
            b = lv[-1][j // 2]
            ax.plot([b[0], a[0]], [b[1], a[1]], color=lighten(c, 0.35), lw=0.55, zorder=8)
        lv.append(q)
    j = int(r.integers(2**d))
    pt = [lv[k][j >> (d - k)] for k in range(d + 1)]
    ax.plot(*zip(*pt), color=RED, lw=1.1, zorder=8.4)
    for k, L in enumerate(lv):
        for a in L:
            ax.add_patch(
                Circle(
                    a,
                    1.75 if k < d else 1.35,
                    fc=lighten(RED, 0.55) if a in pt else 'white',
                    ec=RED if a in pt else c,
                    lw=0.55,
                    zorder=9,
                )
            )
    return pt[-1]


lf = [tree(B0 + 22 + 38 * q, 137, 33, 28, MOSS, s) for q, s in enumerate((3, 5, 11))] + [
    tree(B0 + 22 + 38 * q, 100, 33, 28, MOSS, s) for q, s in enumerate((8, 2, 14))
]
bar = [0.93, 0.08, 0.88, 0.15, 0.97]
by = 41.5
for q, v in enumerate(bar):
    xx = B0 + 13 + q * 20.5
    ax.add_patch(Rectangle((xx, by), 12, 16, fc='white', ec=MOSS, lw=0.5, zorder=9))
    grad(
        xx, by, xx + 12, by + 16 * v, lighten(RED if v > 0.5 else SLATE, 0.7), RED if v > 0.5 else SLATE, 9.2
    )
for q, (a, b) in enumerate(lf[3:]):
    for w_ in range(5):
        bez((a, b - 1.5), (B0 + 19 + w_ * 20.5, by + 16.5), MOSS, 0.35, 0.45, 7, 0.5, vert=True)
for q, (a, b) in enumerate(lf[:3]):
    bez((a, b - 1.5), (B0 + 22 + 38 * q, 102), MOSS, 0.5, 0.6, 7, 0.5, vert=True)
T(B0 + BW / 2, 33.8, r'plateau probability $p$', 7.7)
# stalls -> physics, fingerprint -> trees
for i in range(5):
    for q in (0, 1):
        sx, sy, xb = ST[i, q]
        bez((xb + 1, sy), (B0, 232 - i * 12 - q * 5), SC[i], 0.55 + 0.35 * q, 0.55, 6.4, 0.5)
for r in range(rows):
    yy = gy + (rows - 1 - r) * ch + ch / 2
    bez((gx + cols * cw, yy), (B0, 137 - r * 12), STEEL, 0.7, 0.75, 6.4, 0.5)
for q in range(3):
    bez((B0 + 22 + 38 * q, 164), (B0 + 22 + 38 * q, 139), SAGE, 0.9, 0.9, 7, 0.5, vert=True)
# ============================================================ 4 vote
V0, VW = 390, 102
card(V0, 108, VW, TOP - 108, RED, '4', 'Common shift')
vx = np.linspace(-1, 1, 200)
xv = V0 + 8 + (vx + 1) / 2 * (VW - 16)
tot = np.zeros(200)
pk = [(0.30, (-0.55,)), (0.33, (0.72,)), (0.28, (-0.15,)), (0.31, (0.55, -0.7)), (0.29, (-0.42,))]
for i, (m_, o_) in enumerate(pk):
    f = 0.9 * np.exp(-0.5 * ((vx - m_) / 0.085) ** 2) + sum(
        0.55 * np.exp(-0.5 * ((vx - q) / 0.11) ** 2) for q in o_
    )
    tot += f
    yb_ = 214.5 - i * 12.6
    ax.fill_between(xv, yb_, yb_ + 12.5 * f, color=lighten(SC[i], 0.45), alpha=0.85, lw=0, zorder=10 + i)
    ax.plot(xv, yb_ + 12.5 * f, color=SC[i], lw=0.9, zorder=10.2 + i)
f = np.exp(1.35 * (tot - tot.max()))
yb_ = 123
under(ax, xv, yb_ + 31 * f, RED, yb_, 0.55, 16)
ax.plot(xv, yb_ + 31 * f, color=RED, lw=1.5, zorder=17)
xs_ = xv[np.argmax(f)]
ax.plot([xs_, xs_], [yb_, 228], color=RED, lw=0.7, ls=(0, (2, 1.5)), zorder=16.5)
ax.plot([V0 + 8, V0 + VW - 8], [yb_, yb_], color=INK, lw=0.6, zorder=17)
T(V0 + 9, 146, 'one shift', F_, RED, 'left', h=1.6)
T(V0 + 9, 136.5, 'fits most', F_, RED, 'left', h=1.6)
T(V0 + VW / 2, 115.2, r'common shift $\delta$', 7.7)
for q, v in enumerate(bar):  # probabilities feed the vote
    bez((B0 + BW, 151 - q * 4.6), (V0, 218 - q * 12.6), SC[q], 0.8, 0.8, 6.6, 0.5)
for i in range(5):
    bez((B0 + BW, 226 - i * 6), (V0, 221 - i * 12.6), SAGE, 0.5, 0.6, 6.5, 0.5)
# assignment card
card(V0, 26, VW, 75, OCHRE, '5', 'Weighting')
xx = np.linspace(-1, 1, 160)
xa = V0 + 8 + (xx + 1) / 2 * (VW - 16)
f = np.exp(-0.5 * ((xx - 0.12) / 0.2) ** 2)
ax.plot(xa, 49 + 27 * f, color=RED, lw=1.2, zorder=10)
under(ax, xa, 49 + 27 * f, RED, 49, 0.35, 9)
ax.fill_between(xa, 49, 55, color=FOG, lw=0, zorder=8.8)
ax.plot(xa, np.full(160, 55.0), color=SLATE, lw=0.9, zorder=9.8)
ax.plot([V0 + 8, V0 + VW - 8], [49, 49], color=INK, lw=0.6, zorder=11)
for q, (u, w_) in enumerate(
    ((-0.82, 0), (-0.05, 0.9), (0.08, 1), (0.15, 1), (0.3, 0.75), (0.78, 0.05), (-0.55, 0.1))
):
    node(
        V0 + 8 + (u + 1) / 2 * (VW - 16),
        49,
        2.5,
        RED if w_ > 0.5 else SLATE,
        fc=REDS(0.15 + 0.6 * w_) if w_ > 0.1 else 'white',
        z=13,
        lw=0.6,
    )
T(V0 + 25, 62.5, 'ordinary', F_, '#5E6A77', h=1.4)
T(V0 + 81.5, 75, 'plateau', F_, RED, h=1.4)
T(V0 + VW / 2, 35, r'plateau weight $w$', 7.7)
# ============================================================ 6 tracker
G0, GW = 505, 128
card(G0, 26, GW, TOP - 26, NAVY, '6', 'Filter and smoother')
[t.set_fontsize(8) for t in ax.texts[-1:]]
cx = [G0 + 26, G0 + 55, G0 + 84, G0 + 113]
gy_ = 215
for a, b in zip(cx[:-1], cx[1:]):
    bez((a + 7, gy_ + 1.8), (b - 7, gy_ + 1.8), RED, 1.2, 1, 12, 0.5, arrow=True)
    bez((b - 7, gy_ - 2.2), (a + 7, gy_ - 2.2), ROSE, 0.8, 1, 12, 0.5, ls=(0, (2, 1.3)), arrow=True, hs=2.8)
for k, x_ in enumerate(cx):
    node(x_, gy_, 6.6, RED, lw=1.2)
    T(x_, gy_ - 0.3, '$g$', 8, INK, z=16)
rowsY = [184.5, 134, 83.5]
ci = [0, 3, 4]
for i, (yy, c) in enumerate(zip(rowsY, [SC[j] for j in ci])):
    ax.add_patch(
        FancyBboxPatch(
            (G0 + 5, yy - 32.5),
            GW - 10,
            46.5,
            boxstyle='round,pad=0,rounding_size=5',
            fc=lighten(c, 0.92),
            ec=lighten(c, 0.45),
            lw=0.5,
            ls=(0, (3, 2)),
            zorder=3.2,
        )
    )
    for k, x_ in enumerate(cx):
        d_, b_, z__, s_ = (x_ - 9, yy + 5), (x_ + 5, yy - 7.5), (x_ + 5, yy - 25), (x_ - 10, yy - 25)
        bez((x_ + 3 * (i - 1), gy_ - 6.5), (b_[0] + 1.5, b_[1] + 5), RED, 0.55, 0.55, 4.2, 0.45, vert=True)
        bez(d_, b_, c, 0.7, 0.9, 11, 0.5)
        ax.plot([b_[0]] * 2, [b_[1], z__[1]], color=INK, lw=0.6, zorder=11)
        ax.plot([s_[0], z__[0]], [s_[1]] * 2, color=OCHRE, lw=0.7, zorder=11)
        if k < 3:
            bez(
                (d_[0] + 4.7, d_[1] + 1),
                (cx[k + 1] - 9 - 4.9, d_[1] + 1),
                c,
                0.85,
                1,
                10.5,
                0.5,
                arrow=True,
                hs=2.6,
            )
            bez(
                (cx[k + 1] - 9 - 4.7, d_[1] - 1.6),
                (d_[0] + 4.7, d_[1] - 1.6),
                c,
                0.5,
                0.7,
                10.4,
                0.5,
                ls=(0, (1.6, 1.2)),
            )
        node(*d_, 4.9, c, lw=0.9)
        node(*b_, 4.2, INK, fc='white', lw=0.8)
        node(*z__, 3.5, INK, fc=lighten(SLATE, 0.6) if (i + k) % 4 != 2 else 'white', lw=0.7, shape='s')
        node(*s_, 3, OCHRE, lw=0.7, shape='d')
    T(cx[0] - 9, yy + 4.7, '$d$', 7.4, INK, z=16)
for x_, sh_, c_, t_ in ((G0 + 16, 'd', OCHRE, 'weight'), (G0 + 65, 's', INK, 'observed')):
    node(
        x_,
        38,
        3,
        c_,
        fc=lighten(OCHRE, 0.78) if sh_ == 'd' else lighten(SLATE, 0.6) if sh_ == 's' else 'white',
        shape=sh_,
        lw=0.7,
    )
    T(x_ + 6, 37.8, t_, F_, INK, 'left')
# vote and assignment -> tracker
bez((V0 + VW, 176), (cx[0] - 6.8, gy_), RED, 1.3, 1, 12, 0.5, arrow=True)
for i, yy in enumerate(rowsY):
    bez((V0 + VW, 82 - i * 11), (cx[0] - 14, yy - 25), OCHRE, 0.9, 0.95, 9, 0.5, arrow=True, hs=2.8)
# ============================================================ output
O0 = 645
OW = 65
card(O0, LOW, OW, TOP - LOW, SLATE, '', '')
[p_.remove() for p_ in ax.patches[-1:]]
T(O0 + OW / 2, TOP - 9.5, 'Corrected', 8.3, w='semibold')
T(O0 + OW / 2, TOP - 19, 'readings', 8.3, w='semibold')
u = np.linspace(0, 1, 120)
for i, y0 in enumerate((202, 173.5, 145, 115, 84)):
    base = {
        0: 5.6 * np.sin(20 * u + 1),
        1: 6 * np.sin(17 * u + 2),
        2: 6 * np.sin(23 * u),
        3: 7 * np.cos(8 * u),
        4: 7 * np.cos(7 * u + 0.6),
    }[i]
    dr = 8 * u**1.2 * (1 if i % 2 == 0 else 0.7)
    x_ = O0 + 6 + u * (OW - 12)
    ax.plot(x_, y0 + base + dr, color=SLATE, lw=0.6, alpha=0.75, ls=(0, (2, 1.2)), zorder=8)
    ax.plot(x_, y0 + base, color=SC[i], lw=1.1, zorder=9)
    bez((G0 + GW, 209 - i * 30), (O0, y0), SC[i], 0.9, 0.9, 6.5, 0.5)
for q, (y_, t_) in enumerate(((52, 'reading'), (40, 'corrected'))):
    if q == 0:
        ax.plot([O0 + 4.5, O0 + 12.5], [y_] * 2, color=SLATE, lw=0.8, ls=(0, (2, 1.2)), zorder=9)
    if q == 1:
        ax.plot([O0 + 4.5, O0 + 12.5], [y_] * 2, color=NAVY, lw=1.2, zorder=9)
    T(O0 + 14.5, y_, t_, F_, INK, 'left')
T(O0 + OW / 2, 17, '$y-g-d$', 8, INK)


# ============================================================ loops
def tag(x, y, s_, c):
    t = T(x, y, s_, 7.6, c, z=40)
    e = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    ax.add_patch(
        Rectangle((e.x0 - 0.8, y - 3.7), e.width + 1.6, 7.3, fc='white', ec='none', zorder=39)
    )  # opens the line behind the words


poly([(G0 + 104, 26), (G0 + 104, 18.6), (V0 + 62, 18.6), (V0 + 62, 25.5)], NAVY, 1)
tag(G0 + 26, 18.6, 'forecast of every drift', NAVY)
poly([(V0 + 40, 26), (V0 + 40, 18.6), (A0 + 24, 18.6), (A0 + 24, 25.5)], OCHRE, 1)
tag(B0 + 42, 18.6, 'plateau level and its error, from the calibrated period', '#8A5E14')
poly([(B0 + 14, 26), (B0 + 14, 5.9), (G0 + 118, 5.9), (G0 + 118, 25.5)], PLUM, 1, ls=(0, (3, 1.6)))
tag(V0 + 60, 6, 'safeguard for a single sensor that fails', PLUM)
poly([(cx[1], TOP), (cx[1], 252.5), (V0 + 84, 252.5), (V0 + 84, TOP + 0.5)], RED, 1)
tag(G0 + 14, 253, 'forecast', RED)
save(fig, 'fig_method')
