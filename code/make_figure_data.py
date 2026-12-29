"""Values that the figures take from the records themselves: the examples of Figs. 1 and 3(a,b). usage: python make_figure_data.py"""

import pandas as pd
from common import *
from run_change_experiments import altered, levels

o = {}
# ---- Fig. 1(a): freezing readings of one Bayelva thermometer in every autumn
v = pd.read_pickle(f'{networks.C}/bayelva_v.pkl')['Ts_a_205_31']
for y in range(1999, 2012):
    x = v[f'{y}-09-01':f'{y}-12-20']
    z = x[((x.diff().abs() < 0.03).rolling(24, center=True).sum() >= 22)].dropna()
    o[f'autumn {y}'] = z[(z > -2.5) & (z < 4.5)].values
# ---- Fig. 1(d): humidity readings against the air temperature, all American River sensors
D = networks.arho(clean=False)
T, X = D['TA'].ravel(), D['X'].ravel()
m = np.isfinite(T) & np.isfinite(X)
o['rh_hist'], o['rh_t'], o['rh_x'] = np.histogram2d(
    T[m], X[m], bins=[np.arange(-14, 26.1, 0.5), np.arange(40, 101.1, 0.75)]
)
# ---- Fig. 1(b): stationary periods and plateau of one Samoylov thermometer from July 2012 to June 2013
D = net('samoylov')
tr = plato.track(D['X'], D)[2]
j, i0 = D['sensors'].index('Ts_rim_33'), int(
    np.where(pd.DatetimeIndex(D['t']) == pd.Timestamp('2012-07-01'))[0][0]
)
i1 = i0 + 8766
k0, k1 = i0 // 24, i1 // 24
o.update(
    year_t=(np.arange(i0, i1)[::3] - i0) / 24.0,
    year_y=D['X'][i0:i1, j][::3],
    year_d=(np.arange(k0, k1) * 24 + 12 - i0) / 24.0,
)
o.update(year_L=tr.tk['L'][k0:k1, j], year_ok=tr.tk['ok'][k0:k1, j], year_w=tr.w[k0:k1, j])
np.savez_compressed(os.path.join(OUT, 'figure_data.npz'), **o)
# ---- Fig. 3(a,b): one curve added to Bayelva as drift and as a real change
D, o = net('bayelva'), {}
a, sd = levels(D), SEEDS[0]
g = networks.drift(*D['X'].shape, D['E0'], standard(D)[0], 0.0, sd)[1]
for case in ('drift', 'change'):
    Y, _ = altered(D, g, a, case)
    o[case + '|curve'] = np.array(
        [np.nanmean((Y - D['X'])[b * 240 : (b + 1) * 240]) for b in range(len(epochs(D)))]
    )
    o[case + '|PLATO'] = plato.track(Y, D, sd)[0].mean(1)
    o[case + '|iTransformer'] = bl.RELATIVE['iTransformer'](
        Y, D['E0'], epochs(D), D, amp=standard(D), seed=sd % 3
    ).mean(1)
np.savez_compressed(os.path.join(OUT, 'change_example.npz'), **o)
