"""Effective pillar radius split by gain and track angle, with the phase fixed from the full sample; plus off-lattice nulls."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench
from hexlat import *
ch = sys.argv[1]; det = {v: k for k, v in bench.PUB.items()}[ch]; d = bench.load(det); lat = Lat(ch); q = np.log(.5 * (d.qx + d.qy)); rq = q.groupby(d.run).transform('median').values; tv = np.hypot(d.tx, d.ty).values; out = {}
def fit(m, sp=.35, lat=lat):
    a = [d[k].values[m] for k in ('x', 'y', 'tx', 'ty')]; r = d.r.values[m]; Rs = np.arange(.1, 1.2, .05); L = []
    for R in Rs: L.append(len(r) / 2 * np.log((r - np.log(1 - Shade(lat, R, bench.DP2[det], 28.5, sp)(*a))).var()))
    L = np.array(L); k = min(max(L.argmin(), 1), len(L) - 2); c = np.polyfit(Rs[k - 1:k + 2], L[k - 1:k + 2], 2); return -c[1] / 2 / c[0], 1 / np.sqrt(2 * abs(c[0])), len(r) / 2 * np.log(r.var()) - L.min(), int(m.sum())
t = np.quantile(rq, [0, 1 / 3, 2 / 3, 1]); S = {'all': rq > -9, 'low gain': rq <= t[1], 'high gain': rq > t[2], 'tan<0.1': tv < .1, 'tan 0.1-0.25': (tv >= .1) & (tv < .25), 'tan>0.25': tv >= .25, 'no saturated strip': ~d.sat.values}
for k, m in S.items():
    if m.sum() < 800: continue
    o = fit(m); out[k] = list(map(float, o)); print(f'{ch} {k:18s} n {o[3]:6d} median charge {np.exp(np.median(q[m])):7.0f}: R {o[0]:.3f} ± {o[1]:.3f}  ΔlnL {o[2]:.0f}')
if ch in 'AB':                                                                # nulls: same lattice with the spacing detuned
    n = []
    for f in (.93, .95, .97, 1.03, 1.05, 1.07): l2 = Lat(ch); l2.G = l2.G / f; l2.A = l2.A * f; n.append(fit(S['all'], lat=l2)[2])
    out['null dlnL'] = list(map(float, n)); print('   detuned spacing ΔlnL:', np.round(n, 1))
json.dump(out, open(f'{W}split_{ch}.json', 'w'), indent=1)
