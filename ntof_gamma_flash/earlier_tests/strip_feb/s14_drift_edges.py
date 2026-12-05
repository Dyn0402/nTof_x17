#!/usr/bin/env python
"""s14_drift_edges.py -- does the end of the 223049 pulse move with the drift voltage as the drift time does?
For each plateau (resist 530-550 V) and all bunches without saturation, the mean pulse of MGAS_2 is smoothed
(20 ns) and we measure the onset (3 sigma), the 50 % rise, the 50 % fall after the maximum and the 20 % fall.
Magboltz (results/magboltz_heeth.json) predicts T = 350 ns at drift 1000 V and 460 ns at 500 V (6 mm, E = V/6 mm),
so the end of a drift box should move by +110 ns. Writes results/drift_edges_223049.csv."""
import sys, os, numpy as np, pandas as pd
from scipy.ndimage import uniform_filter1d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE, RES
from s06_run223049 import onset, RAIL, SETTLE_S


def main():
    d = np.load(f'{BASE}/cache/run223049.npz', allow_pickle=True)
    x = d['wf'][:, :-1].astype(np.float64)
    b = np.median(x[:, :1500], 1); y = b[:, None] - x
    sat = (x <= RAIL + 1).any(1)
    res = np.round(d['resist'] / 10) * 10; dr = np.round(d['drift'] / 100) * 100
    ok = (d['tsince'] > 60) & np.isfinite(d['resist']) & ~sat
    rows = []
    for r in (530, 540, 550):
        for dd in (1000, 500):
            s = ok & (res == r) & (dr == dd)
            if s.sum() < 10:
                continue
            m = uniform_filter1d(y[s].mean(0), 20); noise = y[s][:, :1500].mean(0).std()
            i0, _ = onset(m, noise, 1200)
            ip = int(np.argmax(m[:6000])); pk = m[ip]
            r50 = i0 + np.where(m[i0:] > .5 * pk)[0][0]
            f50 = ip + np.where(m[ip:] < .5 * pk)[0][0]; f20 = ip + np.where(m[ip:] < .2 * pk)[0][0]
            rows.append(dict(resist=r, drift=dd, n=int(s.sum()), rise50=int(r50 - i0), peak=int(ip - i0),
                             fall50=int(f50 - i0), fall20=int(f20 - i0), fwhm=int(f50 - r50)))
    df = pd.DataFrame(rows); df.to_csv(f'{RES}/drift_edges_223049.csv', index=False)
    print(df.to_string())


if __name__ == '__main__':
    main()
