"""A soil network that seldom freezes, with each possible calibrated year. usage: python run_wolverton_experiments.py"""

import zipfile
import pandas as pd
from common import *

z = zipfile.ZipFile(f'{networks.RAW}/wolverton/wolverton_creek_snow_soil_data_2007_2016_level1_and_2.zip')
Q = {}
for s in ('site1', 'site2', 'site3', 'site4', 'panther', 'wolverton'):
    d = pd.read_csv(z.open(f'Level 1/clean_wy2007_2016_{s}.csv'), low_memory=False).replace(-9999, np.nan)
    t = pd.to_datetime(d[d.columns[0]], errors='coerce')
    for c in d.columns:
        if 'oil_temp' in c:
            Q[s + '/' + c] = pd.to_numeric(d[c], errors='coerce').groupby(t.dt.floor('h')).mean()
X = pd.DataFrame(Q).asfreq('h')
X = X.where((X > -20) & (X < 35))
out = {}
for y in range(2007, 2012):
    V = X[f'{y}-10-01':'2016-09-30 23:00']
    V = V.loc[:, (V.notna().mean() > 0.7) & (V.iloc[:8760].notna().mean() > 0.7)]
    cl = pd.factorize(pd.Series([c.split('/')[0] for c in V]))[0]
    D = networks._pack(V, cl, ['soil'] * V.shape[1], networks.SOIL, 365, 'Wolverton')
    R, rows = np.ones(V.shape[1], bool), []
    for sd in SEEDS[:5]:
        B = drift(D, sd)
        S, _, tr = plato.track(D['X'] + B, D, sd)
        rows.append(
            {
                'No correction': score(D, B, np.zeros_like(S), R)['all'],
                'PLATO': score(D, B, S, R)['all'],
                'plateaus': int(tr.anc.sum()),
            }
        )
    out[y] = dict(N=V.shape[1], rows=rows)
    print(
        y,
        V.shape[1],
        'sensors',
        rows[0]['plateaus'],
        'with a plateau',
        {n: round(mean([r[n] for r in rows]), 3) for n in ('No correction', 'PLATO')},
        flush=True,
    )
save('wolverton', out)
