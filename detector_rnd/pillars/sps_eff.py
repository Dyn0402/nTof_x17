import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hexlat import *
z = np.load(W + 'sps63.npz'); s = z['live'] & (z['py'] > 180) & (z['py'] < 262) & (np.abs(z['py'] - 156.5) > 3); px, py = z['px'][s], z['py'][s]; b = z['both'][s]; amp = np.where(b, z['ax'][s] + z['ay'][s], 0.)
lat = Lat('SPStel'); d = lat.dist(px, py); rng = np.random.default_rng(0)
# local efficiency from the same strips away from pillars
import pandas as pd
far = d > 1.2; kx = np.round(px * 2).astype(int); ky = (py // 8).astype(int); df = pd.DataFrame(dict(k=kx, q=ky, e=b.astype(float), f=far)); m = df[df.f].groupby(['k', 'q']).e.agg(['mean', 'size']); j = m.reindex(pd.MultiIndex.from_arrays([kx, ky])); e0 = j['mean'].values; ok = (j['size'].values >= 10)
print('efficiency away from pillars', e0[ok].mean(), 'n', ok.sum()); P = []
for a, c in zip([0, .25, .45, .65, .85, 1.1, 1.4, 1.8, 2.2], [.25, .45, .65, .85, 1.1, 1.4, 1.8, 2.2, 2.7]):
    q = ok & (d >= a) & (d < c); n = q.sum(); de = (b[q] - e0[q]).mean(); se = (b[q] - e0[q]).std() / np.sqrt(n); P.append((float(d[q].mean()), float(de), float(se), int(n), float(np.median(amp[q]))))
    print(f'  d {a:.2f}-{c:.2f}: n {n:5d} Δeff {de:+.3f} ± {se:.3f}   median amplitude (misses = 0) {np.median(amp[q]):.0f} ADC')
tot = (b[ok] - e0[ok]).mean(); print(f'  average loss over the cell {100*tot:+.2f} ± {100*(b[ok]-e0[ok]).std()/np.sqrt(ok.sum()):.2f} %')
json.dump(dict(profile=P, eff0=float(e0[ok].mean()), avg=float(tot)), open(W + 'sps_eff.json', 'w'))
