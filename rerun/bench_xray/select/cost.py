"""cost.py -- cost of each cut on the injected points (r > 30 mm) and on Run 1 + 2 candidates with a muon -> cost.csv"""
import numpy as np, pandas as pd, cuts as C
O = C.W + '/select/'; t = pd.read_parquet(O + 'inj_plan.parquet'); t = t[t.r > 30].set_index('event_id'); d = C.load('INJ'); r = C.refs(C.load('A1'))
q = C._cand(d); q = q[(q.strip_x - q.event_id.map(t.sx)).abs().lt(3) & (q.strip_y - q.event_id.map(t.sy)).abs().lt(3)].drop_duplicates('event_id'); N = len(t); n0 = d[d.event_id.isin(t.index)].groupby('event_id').nstr.max()
print('injected', N, 'clean event', round((n0 < C.NSTR).mean(), 3), 'separate region in both views at the place', round(len(q) / N, 3)); da = (q.asym - np.where(q.anys, r['asym_split'], r['asym'])).abs() < np.where(q.sat_x | q.sat_y, 1.5, 1) * C.AS; rtp = q.rtu_x.fillna(q.rt_x)
K = {'onset': (q.ds - r['ds']).abs() <= C.DS, 'charge balance': da, 'profile likeness': q.cos > C.COS, 'X duration': rtp.between(C.RT_LO, C.RT_PT), 'Y duration': q.rt_y < C.RTY, 'X width': q.rs_x < C.RSX, 'Y width': q.rs_y < C.RSY, 'regions': q.nreg <= C.NREG}
R = pd.DataFrame({k: [v.mean(), ] for k, v in K.items()}, index=['injected, pass']).T; al = np.logical_and.reduce(list(K.values())); R['only this cut fails'] = [(~v & np.logical_and.reduce([w for j, w in K.items() if j != k])).mean() for k, v in K.items()]; print('all', round(al.mean(), 3))
F = {k: 0 for k in K}; tot = 0
for row in ('A1', 'A2'): f = C.refs(C.load(row)); x = C.clean(C.load(row)); print(row, 'events kept by the clean cut', round(x.event_id.nunique() / C.load(row).event_id.nunique(), 3))
print(R.round(3).to_string()); R.to_csv(O + 'cost.csv')
