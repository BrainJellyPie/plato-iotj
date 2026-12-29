"""Build the hourly tables that the experiments read from the downloaded files (see README.md for the folder layout).

usage: python prepare_data.py
"""

import glob, os, re
import pandas as pd
import networks


def soil(k):
    """Level 1 soil temperatures and quality flags of one station; half-hourly years are averaged to hours."""
    F = sorted(glob.glob(f'{networks.RAW}/{k}/soil_lv1/*lv1*.dat'))
    d = pd.concat([pd.read_csv(f, na_values=['NA'], low_memory=False) for f in F])
    d.index = pd.to_datetime(d.pop('UTC'))
    d = d[~d.index.duplicated()].sort_index()
    v = d[[c for c in d if c.startswith('Ts_') and not c.endswith('_fl')]]
    f = d[[c + '_fl' for c in v]]
    f.columns = v.columns
    if (d.index.minute != 0).any():
        v, f = v.resample('h').mean(), f.resample('h').max()
    return v, f


def american_river():
    """Level 1 (quality-checked measurements, gaps marked by -999), hourly means. Level 2 is filled from other nodes and is not used."""
    o = {}
    R = f'{networks.RAW}/arho/American_River_sensor_network_2014-2017/Level_1'
    for y in ('2014', '2015', '2016', '2017'):
        for f in sorted(glob.glob(f'{R}/{y}/*/*.csv') + glob.glob(f'{R}/{y}/*/*.dat')):
            m = re.search(r'node[_ ]?(\d+)', f, re.I)
            if not m:
                continue
            try:
                d = pd.read_csv(f, low_memory=False, encoding='latin-1')
            except Exception as e:
                print('skipped', os.path.basename(f), e)
                continue
            d.columns = [c.strip() for c in d.columns]
            t = pd.to_datetime(d[d.columns[0]], errors='coerce', format='mixed')
            d = d.drop(columns=[d.columns[0]]).apply(pd.to_numeric, errors='coerce')
            d = d.where(d > -900)
            d.index = t
            d = d[d.index.notna()]
            d = d[~d.index.duplicated()]
            o.setdefault((f.split('/')[-2], int(m[1])), []).append(d.resample('h').mean())
    o = {k: pd.concat(v).sort_index() for k, v in o.items()}
    return {k: v[~v.index.duplicated()] for k, v in o.items()}


if __name__ == '__main__':
    os.makedirs(networks.C, exist_ok=True)
    for k in ('samoylov', 'bayelva'):
        v, f = soil(k)
        v.to_pickle(f'{networks.C}/{k}_v.pkl')
        f.to_pickle(f'{networks.C}/{k}_f.pkl')
    pd.to_pickle(american_river(), f'{networks.C}/arho.pkl')
    from common import NETS, net, reach

    for k in NETS:  # Freiburg and Borneo are read from their csv files here
        D = net(k)
        print(
            D['name'],
            D['X'].shape[1],
            'sensors',
            int(reach(D).sum()),
            'with a fixed point',
            D['t'][0],
            D['t'][-1],
        )
