"""Rows of the result tables of the paper and of its supplement, as LaTeX, from the files in results/.

usage: python make_tables.py            all tables, written to tables/
       python make_tables.py II S-VII   only these tables
"""

import os, sys
import numpy as np
from scipy.stats import t as student
from figdata import *

TABLES = os.environ.get('PLATO_TABLES', os.path.join(ROOT, 'tables'))
AIR, THREE = ['arho', 'freiburg', 'safe'], ['samoylov', 'bayelva', 'arho']
LONG = dict(samoylov='Samoylov', bayelva='Bayelva', arho='American River', freiburg='Freiburg', safe='Borneo')
UNIT = dict(samoylov=r'\dg', bayelva=r'\dg', arho=r'\rh')
RULE = {'T': 'Threshold rule (T)', 'T+M': r'Threshold rule with network mean (T\,+\,M)'}
SHORT_RULE = {'T': 'Threshold rule (T)', 'T+M': r'T\,+\,M'}
GAP, MID = r'\addlinespace[2pt]', r'\midrule'
mean = lambda v: float(np.mean(v))
head = lambda t, n=6: rf'\multicolumn{{{n}}}{{@{{}}l}}{{\textit{{{t}}}}}\\'


def row(name, cells, end=r'\\'):
    return name + ' & ' + ' & '.join(cells) + end


def num(v, d=3):
    return '' if v is None or np.isnan(v) else f'{v:.{d}f}'


def signed(v):
    return f'$-${abs(v):.1f}' if v < 0 else f'$+${v:.1f}'


def errors(k, m, kind=''):
    """Errors of a method in all realizations of the main comparison, for the better of its versions."""
    d = comparison(k, kind)
    return np.array([r[best(d, m)[1]]['all'] for r in d['rows']])


def table_2():
    out = []
    short = {'Homogenization': 'Hom.', 'iTransformer': 'iTr.', 'Percentile rule': 'Perc.', 'T+M': r'T\,+\,M'}
    for ms, title in ((BLIND, 'Best blind method'), (RULES, 'Best rule')):
        names = [min(ms, key=lambda m: errors(k, m).mean()) for k in NETS]
        c = []
        for k, m in zip(NETS, names):
            p, b = errors(k, 'PLATO'), errors(k, m)
            d = p - b
            h = student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            f = 100 / b.mean()
            c.append((f * d.mean(), f * (d.mean() - h), f * (d.mean() + h), int((d < 0).sum())))
        out.append(row(title, [short.get(m, m) for m in names]))
        for i, t in enumerate(('Difference', 'Lower limit', 'Upper limit')):
            out.append(row(rf'\quad {t} (\%)', [signed(x[i]) for x in c]))
        out.append(row(r'\quad PLATO better in', [str(x[3]) for x in c], r'\\' + GAP))
    z = J('nodrift')
    out.append(row(r'RMSE, no added drift (\dg{} or \rh)', [num(mean(z[k]), 2) for k in NETS]))
    n = sum(int((errors(k, 'PLATO') < errors(k, m)).sum()) for k in NETS for m in BLIND)
    print(
        'realizations in which PLATO has a smaller error than a blind method:',
        n,
        'of',
        sum(len(errors(k, m)) for k in NETS for m in BLIND),
    )
    return out


def span(v, d):
    a, b = f'{min(v):.{d}f}', f'{max(v):.{d}f}'
    return a if a == b else f'{a} to {b}'


def table_3():
    S, B, A = J('samoylov')['rows'], J('bayelva')['neighbors'], J('american_river')['excluded 20-95']
    s = lambda n, q: mean([abs(r[n][q]) for r in S])
    rules = ['T+M|' + v for v in VERSIONS]
    three = lambda f, d=2: [num(f('No correction'), d), span([f(n) for n in rules], d), num(f('PLATO'), d)]
    return [
        row('Samoylov, 11 withheld', [r'Median (\dg)', *three(lambda n: s(n, 'median'))]),
        row(r'\quad thermometers', [r'RMS (\dg)', *three(lambda n: s(n, 'rms'))], r'\\' + GAP),
        row('Bayelva, 9 marked', [r'RMS (\dg)', *three(lambda n: B[n]['marked'])]),
        row(r'\quad without 19~cm', [r'RMS (\dg)', *three(lambda n: B[n]['without 19 cm'])], r'\\' + GAP),
        row('American R., 9 excluded', [r'RMS (\rh)', *three(lambda n: A[n], 1)]),
    ]


def table_change():
    C, N = {k: J('change_' + k) for k in NETS}, {k: J('changetrain_' + k) for k in NETS}
    big = {k: C[k]['rows'][str(C[k]['x'][0])] for k in NETS}
    small = {k: C[k]['rows'][str(C[k]['x'][1])] for k in NETS}
    part = lambda q, m, c: 100 * mean([r[c][m][0] for r in q])
    # after a real change the correct estimate is zero, so its whole size is an error
    left = (
        lambda q, m, c: 100
        * mean([r[c][m][1 if c == 'drift' else 2] for r in q])
        / mean([r[c]['size'] for r in q])
    )
    version = {
        k: 'T+M|' + min(VERSIONS, key=lambda v: mean([r['drift']['T+M|' + v][1] for r in big[k]]))
        for k in NETS
    }
    whole = lambda v: '0' if round(v) == 0 else (f'$-${abs(v):.0f}' if v < 0 else f'{v:.0f}')
    pair = lambda f: [whole(f(k, c)) for k in NETS for c in ('drift', 'change')]
    out = [head('Part removed', 11)]
    for m in RELATIVE + LEARNED:
        out += [MID] if m == 'PRNet' else []
        out.append(row(m, pair(lambda k, c: part(big[k], m, c))))
    out.append(MID)
    for m in ('PRNet', 'STGNN', 'iTransformer'):
        out.append(row(m + ', also with change', pair(lambda k, c: 100 * mean([r[c][0] for r in N[k][m]]))))
    out += [
        MID,
        row(
            'Deepest thermometers constant',
            [x if i < 4 else '' for i, x in enumerate(pair(lambda k, c: part(big[k], 'Deepest sensors', c)))],
        ),
        MID,
    ]
    out.append(row('Percentile rule', pair(lambda k, c: part(big[k], 'Percentile rule', c))))
    out.append(row(RULE['T+M'], pair(lambda k, c: part(big[k], version[k], c))))
    out += [
        MID,
        row('PLATO', pair(lambda k, c: part(big[k], 'PLATO', c))),
        row('PLATO, smaller curve', pair(lambda k, c: part(small[k], 'PLATO', c))),
    ]
    out += [MID, head('RMSE that remains, relative to the added difference', 11)]
    b = {
        k: min(
            versions(big[k][0]['drift']),
            key=lambda m: max(left(big[k], m, 'drift'), left(big[k], m, 'change')),
        )
        for k in NETS
    }
    print('best blind method of the lower part:', b)
    out.append(row('Best blind method', pair(lambda k, c: left(big[k], b[k], c))))
    out.append(row(RULE['T+M'], pair(lambda k, c: left(big[k], version[k], c))))
    out += [
        row('PLATO', pair(lambda k, c: left(big[k], 'PLATO', c))),
        row('PLATO, smaller curve', pair(lambda k, c: left(small[k], 'PLATO', c))),
    ]
    return out


def table_hidden():
    H = {k: J('hidden_' + k) for k in NETS}
    f = lambda m: [num(mean([r[m] for r in H[k]])) for k in NETS]
    return [
        row('No correction', f('No correction')),
        row('Best blind', [num(blind(H[k])[0]) for k in NETS]),
        row(r'T\,+\,M', f('T+M')),
        row('PLATO', f('PLATO')),
    ]


def table_rmse():
    out = []
    for m in ['No correction'] + BLIND + RULES + ['PLATO']:
        out += [MID] if m in ('Consensus', 'PRNet', 'Percentile rule', 'PLATO') else []
        out.append(
            row(RULE.get(m, m), [f'{errors(k, m).mean():.3f} ({errors(k, m).std(ddof=1):.3f})' for k in NETS])
        )
    k = 'freiburg'
    d = [r['combined'] for r in comparison(k)['rows']]
    n = min(d[0], key=lambda n: mean([r[n] for r in d]))
    print(
        'Freiburg, shared drift of the rule with the individual drift of a relative method:',
        n,
        round(mean([r[n] for r in d]), 2),
    )
    return out


def table_reach():
    D, out = {k: comparison(k) for k in NETS}, []
    for key, t in (
        ('reach', 'Sensors that meet a fixed point'),
        ('never', 'Sensors that never meet a fixed point'),
    ):
        out += ([GAP] if out else []) + [head(t)]
        for m in ('No correction', 'T', 'T+M', 'PLATO'):
            out.append(row(r'\quad ' + SHORT_RULE.get(m, m), [num(average(D[k], m, key)) for k in NETS]))
    return out


def table_year():
    C = {k: J('calyear_' + k) for k in THREE}
    f = lambda names: [num(min(mean(r[n]) for n in names)) for k in THREE for r in C[k].values()]
    return [
        row('No correction', f(['No correction'])),
        row(r'Best version of T\,+\,M', f(['T+M|' + v for v in VERSIONS])),
        row('PLATO', f(['PLATO'])),
    ]


def table_direction():
    rows = {
        (k, up): [r for r in comparison(k)['rows'] if (r['sign'] > 0) == up]
        for k in AIR
        for up in (False, True)
    }
    f = lambda k, up, m: mean([r[m]['all'] for r in rows[k, up]])
    g = lambda k, up: min(f(k, up, m) for m in versions(rows[k, up][0]))
    both = [(k, up) for up in (False, True) for k in AIR]
    return [
        row('No correction', [num(f(*q, 'No correction')) for q in both]),
        row('Best blind', [num(g(*q)) for q in both]),
        row('PLATO', [num(f(*q, 'PLATO')) for q in both]),
    ]


def table_size():
    out = []
    for k in THREE:
        S = J('size_' + k)
        fill = r' &' * (5 - len(S['x'])) + r'\\'
        out += ([GAP] if out else []) + [
            row(rf'\textit{{{LONG[k]}}} ({UNIT[k]})', [f'{x:g}' for x in S['x']], fill)
        ]
        for m, t in (
            ('No correction', 'No correction'),
            (None, 'Best blind'),
            ('T+M', r'T\,+\,M'),
            ('PLATO', 'PLATO'),
        ):
            out.append(
                row(
                    r'\quad ' + t,
                    [num(blind(o)[0] if m is None else mean([q[m] for q in o])) for o in S['y']],
                    fill,
                )
            )
    return out


def table_single():
    S, out = {k: J('single_' + k) for k in NETS}, []
    f = lambda k, m, i: mean([r[m][i] for r in S[k]])
    for m in ['No correction'] + BLIND + ['T', 'PLATO']:
        out += [MID] if m in ('Consensus', 'PRNet', 'T') else []
        c = []
        for k in NETS:
            n = min([q for q in (m, m + ' (shrunk)') if q in S[k][0]], key=lambda q: f(k, q, 0))
            c += [num(f(k, n, 0)), num(f(k, n, 1))]
        out.append(row(SHORT_RULE.get(m, m), c))
    return out


def table_ageing():
    f = lambda ms: [num(min(errors(k, m, '_ageing').mean() for m in ms)) for k in NETS]
    return [
        row('No correction', f(['No correction'])),
        row('Best blind', f(BLIND)),
        row('Best rule', f(RULES)),
        row('PLATO', f(['PLATO'])),
    ]


def table_components():
    V, out = {k: J('components_' + k)['rows'] for k in NETS}, []
    names = {
        'full': 'PLATO',
        'no classifier': 'Without the classifier',
        'one-variable classifier': 'One-variable classifier',
        'no plausibility check': 'Without the plausibility check',
        'no shared drift': 'Without the shared drift',
        'no backward pass': 'Without the backward pass',
        'no common-shift step': 'Without the common-shift step',
        'fixed rates and levels': 'Without learned rates and levels',
    }
    for g, t in (('standard', 'Standard drift'), ('tripled', 'Shared drift tripled')):
        out += ([GAP] if out else []) + [head(t)]
        out += [row(r'\quad ' + b, [num(mean(V[k][f'{g}|{a}'])) for k in NETS]) for a, b in names.items()]
    return out


def table_classifier():
    Q = J('classifier')
    names = {
        'distance to the plateau level': 'Distance to the plateau level',
        'plausibility check': 'Plausib. check, ranked by length',
        'classifier': 'Classifier',
        'classifier and check': 'Classifier and plausib. check',
        'weight': 'Weight $w_n$',
        'classifier of other networks': 'Classifier of other networks',
    }
    return [row(b, [num(mean(Q[k][a])) for k in NETS]) for a, b in names.items()]


def table_failure():
    F = {k: J('failure_' + k) for k in NETS}
    names = {
        'No correction': 'No correction',
        'T+M': RULE['T+M'],
        'PLATO': 'PLATO',
        'no safeguard': 'Without the safeguard for single sensors',
        'no shared drift': 'Without the shared drift',
    }
    return [
        row(b, [num(mean([r[a][q] for r in F[k]])) for k in NETS for q in ('all', 'failed')])
        for a, b in names.items()
    ]


def table_sweep(k):
    S, out = J('sweep_' + k), []
    for part, title, label in (
        ('amplitude', 'Shared drift relative to standard', lambda x: f'{x:g}'),
        ('share', 'Shared part of the variance', lambda x: f'{x:g}'),
        ('anchors', 'Sensors at a fixed point', lambda x: f'{x:g}'),
        ('rare', 'Years between fixed points', lambda x: f'{x:g}'),
        ('loss', 'Readings lost at random', lambda x: rf'{100 * x:.0f}\%'),
        ('outage', 'Readings lost in 5-day gaps', lambda x: rf'{100 * x:.0f}\%'),
        ('gain', 'Largest error of the gain', lambda x: rf'{x:g}\%'),
    ):
        xs, ys = S[part]['x'], S[part]['y']
        fill = ' &' * (7 - len(xs)) + r'\\'
        out += ([GAP] if out else []) + [row(rf'\textit{{{title}}}', [label(x) for x in xs], fill)]
        f = lambda m: [num(mean([q[m] for q in y])) for y in ys]
        out.append(row(r'\quad No correction', f('No correction'), fill))
        if part == 'share':
            out.append(row(r'\quad Best blind', [num(blind(y)[0]) for y in ys], fill))
        if part == 'amplitude':
            out.append(
                row(
                    r'\quad T\,+\,M',
                    [num(min(mean([q['T+M|' + v] for q in y]) for v in VERSIONS)) for y in ys],
                    fill,
                )
            )
        elif part != 'rare':
            out.append(row(r'\quad T\,+\,M', f('T+M'), fill))
        out.append(row(r'\quad PLATO', f('PLATO'), fill))
    return out


def table_online():
    O = {k: J('online_' + k) for k in NETS}
    f = lambda k, n: float(np.sqrt(np.mean([r[n] ** 2 for r in O[k]])))
    out = [row('No correction', [num(f(k, 'No correction')) for k in NETS])]
    out.append(row('Best blind, full record', [num(min(f(k, n) for n in versions(O[k][0]))) for k in NETS]))
    out.append(row('PLATO, data available so far', [num(f(k, 'PLATO, data so far')) for k in NETS]))
    return out + [row('PLATO, full record', [num(f(k, 'PLATO, full record')) for k in NETS])]


def table_transfer():
    T, out = J('transfer'), []
    for a in NETS:
        out.append(
            row(
                LONG[a],
                [
                    (
                        num(errors(b, 'PLATO').mean())
                        if a == b
                        else (num(mean(T[f'{a}>{b}'])) if f'{a}>{b}' in T else '')
                    )
                    for b in NETS
                ],
            )
        )
    return out + [MID + ' ' + row('Best rule', [num(min(errors(k, m).mean() for m in RULES)) for k in NETS])]


def table_sensitivity():
    S = J('sensitivity')
    names = {
        'stay': 'Shortest plateau in the calibrated period',
        'horizon': 'Time span of the plausibility check',
        'margin': 'Margin of the plausibility check',
        'still': r'Threshold $\rho$ for the spread',
        'tol': 'Tolerance around the plateau level',
        'near': 'Search range around $c$',
        'r_tok': 'Error of a single period, $r_p^{1/2}$',
        'r_lvl': r'Smallest error of a plateau level, $r_s^{1/2}$',
        'jump': 'Prior probability of a common shift',
        'prior': r'Weight $\kappa$ of the starting rates',
        'iters': 'Iterations',
    }
    f = lambda k, a: ' / '.join(f"{v / S[k]['default']:.2f}" for v in S[k][a])
    return [row(b, [f(k, a) for k in NETS]) for a, b in names.items()]


VERSION_ROWS = {
    'T+M|first': r'T\,+\,M, first version',
    'T+M|second': r'T\,+\,M, second version',
    'T+M|third': r'T\,+\,M, third version',
}


def table_samoylov():
    S, out = J('samoylov')['rows'], []
    f = lambda n, q: mean([abs(r[n][q]) for r in S])
    for m in ['No correction'] + BLIND + list(VERSION_ROWS) + ['PLATO']:
        out += [MID] if m in ('Consensus', 'PRNet', 'T+M|first', 'PLATO') else []
        n = m + ' (shrunk)' if m in BLIND and f(m, 'rms') > f(m + ' (shrunk)', 'rms') else m
        closer = sum(abs(r[n]['median']) < abs(r['No correction']['median']) - 0.005 for r in S)
        out.append(
            row(
                VERSION_ROWS.get(m, m),
                [num(f(n, 'median')), num(f(n, 'rms')), '' if m == 'No correction' else str(closer)],
            )
        )
    return out


def table_american_river():
    A, out = J('american_river'), []
    for m in ['No correction'] + BLIND + ['Percentile rule'] + list(VERSION_ROWS) + ['PLATO']:
        out += [MID] if m in ('Consensus', 'PRNet', 'Percentile rule', 'PLATO') else []
        out.append(
            row(
                VERSION_ROWS.get(m, m),
                [
                    num(A[g][m], 1)
                    for g in (
                        'excluded 20-50',
                        'excluded 50-80',
                        'excluded 80-95',
                        'excluded 20-95',
                        'kept 20-95',
                    )
                ],
            )
        )
    return out


def table_detection():
    D = J('bayelva')['detection']
    return [
        row(VERSION_ROWS.get(m, m), [num(v[0]), f'{v[1]:.3f} to {v[2]:.3f}'])
        for m, v in sorted(D.items(), key=lambda q: -q[1][0])
    ]


def table_bayelva():
    B, out = J('bayelva')['neighbors'], []
    for m in ['No correction'] + BLIND + ['Percentile rule'] + list(VERSION_ROWS) + ['PLATO']:
        out += [MID] if m in ('Consensus', 'PRNet', 'Percentile rule', 'PLATO') else []
        out.append(
            row(VERSION_ROWS.get(m, m), [num(B[m][g], 2) for g in ('marked', 'without 19 cm', 'unmarked')])
        )
    return out


ALL = {
    'II': table_2,
    'III': table_3,
    'S-V': table_change,
    'S-VI': table_hidden,
    'S-VII': table_rmse,
    'S-VIII': table_reach,
    'S-IX': table_year,
    'S-X': table_direction,
    'S-XI': table_size,
    'S-XII': table_single,
    'S-XIII': table_ageing,
    'S-XIV': table_components,
    'S-XV': table_classifier,
    'S-XVI': table_failure,
    'S-XVII': lambda: table_sweep('samoylov'),
    'S-XVIII': lambda: table_sweep('bayelva'),
    'S-XIX': lambda: table_sweep('arho'),
    'S-XX': table_online,
    'S-XXI': table_transfer,
    'S-XXII': table_sensitivity,
    'S-XXIII': table_samoylov,
    'S-XXIV': table_american_river,
    'S-XXV': table_detection,
    'S-XXVI': table_bayelva,
}
if __name__ == '__main__':
    os.makedirs(TABLES, exist_ok=True)
    for name in sys.argv[1:] or ALL:
        with open(os.path.join(TABLES, f'table_{name}.tex'), 'w') as h:
            h.write('\n'.join(ALL[name]()) + '\n')
        print('table', name)
