"""Field networks used in the study. Every loader returns an hourly record without injected drift plus the metadata the tracker needs."""

import numpy as np, pandas as pd, os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RAW = os.environ.get('PLATO_DATA', os.path.join(ROOT, 'data'))  # downloaded field data
C = os.environ.get('PLATO_CACHE', os.path.join(ROOT, 'cache'))  # hourly tables and trained neural networks
SOIL = dict(
    kind='soil',
    c=0.0,
    win=24,
    still=0.12,
    tol=0.06,
    stay=5,
    near=0.4,
    admit=(150, 0.3),
    r_tok=0.03,
    r_lvl=0.03,
    span=4.0,
    block=240,
    unit='°C',
)
AIR = dict(
    kind='air',
    c=100.0,
    win=6,
    still=3.0,
    tol=2.0,
    stay=2,
    near=12.0,
    admit=(20, 4.0),
    r_tok=0.8,
    r_lvl=0.8,
    span=30.0,
    block=240,
    unit='% RH',
)


def stable(X, wet, lim, q=0.99):
    """Networks for the injection study keep only sensors that did not already drift: the wet-season ceiling of every year must stay within lim."""
    Y = X[X.index.month.isin(wet)]
    g = Y.groupby(Y.index.year + (Y.index.month > 9))
    c = g.quantile(q).where(g.count() > 500)
    return X.columns[((c.max() - c.min()) <= lim) & (c.notna().sum() >= 2)]


def ice_deficit(T):
    """How far below 100 % (over liquid water) air saturated over ice reads at T degC."""
    w = 6.112 * np.exp(17.62 * T / (243.12 + T))
    i = 6.112 * np.exp(22.46 * T / (272.62 + T))
    return np.where(T < 0, 100 * (1 - i / w), 0.0)


def _air(TA, X, cl):  # node temperature; gaps take the cluster mean, then the network mean
    TA = TA.reindex(index=X.index, columns=X.columns)
    TA = TA.where((TA > -45) & (TA < 55))
    g = pd.Series(cl, index=TA.columns)
    m = TA.T.groupby(g).mean().T
    A = TA.values
    M = np.stack([m[k].values for k in cl], 1)
    N = np.repeat(np.nanmean(A, 1)[:, None], A.shape[1], 1)
    A = np.where(np.isfinite(A), A, np.where(np.isfinite(M), M, N))
    return pd.DataFrame(A).interpolate(limit_direction='both').values


def _pack(X, cl, groups, spec, e0_days, name, TA=None):
    return dict(
        X=X.values.astype(float),
        TA=None if TA is None else _air(TA, X, cl),
        t=X.index,
        sensors=[str(c) for c in X.columns],
        cl=np.asarray(cl),
        group=np.asarray(groups),
        E0=24 * e0_days,
        name=name,
        **spec,
    )


def samoylov():
    v = pd.read_pickle(f'{C}/samoylov_v.pkl')['2010-09-01':'2019-03-31 23:00']
    v = v[[c for c in v if v[c].notna().mean() > 0.8]]
    cl = [c.split('_')[1] for c in v]
    g = [{'icewegde': 'ice wedge', 'borehole': 'borehole'}.get(k, 'active layer') for k in cl]
    return _pack(v, pd.factorize(pd.Series(cl))[0], g, SOIL, 365, 'Samoylov')


def bayelva():
    v = pd.read_pickle(f'{C}/bayelva_v.pkl')['2009-09-01':'2017-12-31 23:00']
    v = v[
        [
            c
            for c in v
            if (c.startswith(('Ts_c_', 'Ts_d_')) or c in ('Ts_b_53', 'Ts_b_93', 'Ts_b_143'))
            and v[c].notna().mean() > 0.8
        ]
    ]
    cl = [c.split('_')[1] for c in v]
    g = [{'d': 'borehole'}.get(k, 'active layer') for k in cl]
    return _pack(v, pd.factorize(pd.Series(cl))[0], g, SOIL, 365, 'Bayelva')


def drift(T, N, E0, com, ind, seed, kind='walk', cohort=None):
    """Injected drift after the calibrated epoch: a common part shared by the network and an individual part per sensor."""
    r = np.random.default_rng(100 + seed)
    t = np.clip((np.arange(T) - E0) / (T - E0), 0, 1)
    k = np.linspace(0, 1, 7)

    def one():
        if kind == 'walk':
            f = np.interp(t, k, np.r_[0, np.cumsum(r.normal(0, 1, 6))])
        elif kind == 'linear':
            f = t * r.choice([-1, 1])
        elif kind == 'ageing':
            f = (1 - np.exp(-t * r.uniform(2, 5))) * r.choice([-1, 1])
        elif kind == 'steps':
            f = np.zeros(T)
            for q in r.uniform(0.05, 0.95, 4):
                f = f + r.normal() * (t > q)
        return f / max(abs(f).max(), 1e-9)

    c = one() * com
    I = np.stack([one() for _ in range(N)], 1) * ind * r.uniform(0.3, 1, N)
    return c[:, None] + I, c, I


AMP = dict(soil=(1.5, 0.5), air=(8.0, 3.0))


def arho(clean=True):
    O = pd.read_pickle(f'{C}/arho.pkl')
    ix = pd.date_range('2013-10-01', '2017-09-30 23:00', freq='h')
    X = pd.DataFrame(
        {
            f'{k[0]}/{k[1]}': v[[q for q in v if q.startswith('RH(')][0]].reindex(ix)
            for k, v in O.items()
            if any(q.startswith('RH(') for q in v)
        }
    )
    X = X.where((X > 1) & (X <= 101))
    cov = X.notna().resample('MS').mean()
    X = X.loc[:, (cov.iloc[:12].mean() > 0.5) & (cov.mean() > 0.6)]
    if clean:
        X = X[stable(X, (11, 12, 1, 2, 3, 4), 2.0)]
    cl = [c.split('/')[0] for c in X]
    f = (
        lambda v: v[[q for q in v if q.lower().startswith(('temp_c1', 'temprature', 'temperature'))]]
        .reindex(ix)
        .bfill(axis=1)
        .iloc[:, 0]
    )
    TA = pd.DataFrame({f'{k[0]}/{k[1]}': f(v) for k, v in O.items() if f'{k[0]}/{k[1]}' in X})
    return _pack(X, pd.factorize(pd.Series(cl))[0], cl, AIR, 365, 'American River', TA)


def freiburg():
    f = f'{C}/freiburg.pkl'
    if not os.path.exists(f):
        d = pd.read_csv(
            f'{RAW}/freiburg/Freiburg_AWS_20220901_20230831_gap_filled_data_ta_rh_Plein_et_al.csv',
            skiprows=1,
            header=None,
            names=['t', 's', 'v', 'x', 'k'],
        )
        d = d[d.k == 'observed']
        d['t'] = pd.to_datetime(d.t).dt.tz_localize(None)
        d['v'] = d.v.str[:2]
        d.pivot_table(index='t', columns=['v', 's'], values='x').resample('h').mean().to_pickle(f)
    Z = pd.read_pickle(f)
    X = Z['RH']
    X = X.loc[:, X.notna().mean() > 0.8]
    return _pack(X, np.zeros(X.shape[1], int), ['street'] * X.shape[1], AIR, 120, 'Freiburg', Z['Ta'])


def safe(clean=True):
    f = f'{C}/safe.pkl'
    if not os.path.exists(f):
        d = pd.read_csv(f'{RAW}/safe/Microclimate1319.csv', low_memory=False, encoding='latin-1')
        d['t'] = pd.to_datetime(d.time, errors='coerce', utc=True, format='mixed').dt.tz_localize(None)
        d['RH'] = pd.to_numeric(d.RH, errors='coerce')
        d = d[d.t.notna() & (d.RH > 1) & (d.RH <= 101) & (d.LoggerType == 'Lascar')]
        d['k'] = d.Plot + '/' + d.LoggerID.astype(str)
        d['h'] = d.t.dt.floor('h')
        d.pivot_table(index='h', columns='k', values='RH').asfreq('h').to_pickle(f)
    X = pd.read_pickle(f)['2013-06-15':'2015-10-20']
    cov = X.notna().resample('MS').mean()
    X = X.loc[:, (cov.iloc[:6].mean() > 0.6) & (cov.mean() > 0.6)]
    if clean:
        c = X.resample('90D').quantile(0.95)
        X = X.loc[:, ((c.max() - c.min()) <= 2.0) & (X.quantile(0.25) < 98)]
    cl = [c.split('_')[0] for c in X]
    return _pack(X, pd.factorize(pd.Series(cl))[0], cl, AIR, 182, 'Borneo')


ALL = dict(samoylov=samoylov, bayelva=bayelva, arho=arho, freiburg=freiburg, safe=safe)


# ------------------------------------------------ records with drift that really happened (nothing injected)
def bayelva_real():
    """Profile a, September 1998 to December 2011: 29 thermometers, several of which the station's engineers flagged as drifted."""
    v = pd.read_pickle(f'{C}/bayelva_v.pkl')['1998-09-14':'2011-12-31 23:00']
    f = pd.read_pickle(f'{C}/bayelva_f.pkl')['1998-09-14':'2011-12-31 23:00']
    k = [c for c in v if c.startswith('Ts_a_') and not c.endswith('_v') and v[c].notna().mean() > 0.5]
    x = v[k].where((v[k] > -30) & (v[k] < 25)).where(~f[k].isin([2, 3, 4, 5, 6]))
    D = _pack(x, [0] * len(k), ['profile a'] * len(k), SOIL, 475, 'Bayelva a')
    D['flag'] = (f[k] == 7).values
    D['depth'] = np.array([int(c.split('_')[3]) for c in k])
    return D


def samoylov_real():
    """August 2002 to March 2019 without a break in the calibration chain."""
    v = pd.read_pickle(f'{C}/samoylov_v.pkl')['2002-08-26':'2019-03-31 23:00']
    k = [c for c in v if c.split('_')[1] in ('center', 'slope', 'rim', 'icewegde')]
    cl = [c.split('_')[1] for c in k]
    return _pack(
        v[k],
        pd.factorize(pd.Series(cl))[0],
        ['ice wedge' if c == 'icewegde' else 'active layer' for c in cl],
        SOIL,
        370,
        'Samoylov 2002',
    )
