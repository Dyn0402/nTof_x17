"""export_30dec.py -- tables of rounds 5 and 8 behind the page of 30 December -> data/early.json, and a fresh data/efficiency.json (early_efficiency.csv of 30 December). Plain CSV reading, no fits.
early.json: hard = data / Geant4 of the 3-7 MeV pulses per time bin (since 31 December: holistic10/gamma10/hard_time.csv, ROOM1231 with measured capture photons); caps = capsule capture tracks, data / Geant4 (holistic8/verify/w/comb.csv, primary case, times BOUND: fewer captures with bound hydrogen, holistic10/refroom10)."""
import json, os
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/'
def out(n, d): json.dump(d, open(f'{H}/data/{n}.json', 'w'), separators=(',', ':')); print(n, json.dumps(d)[:900])
f = pd.read_csv(W + 'holistic10/gamma10/hard_time.csv'); BOUND = [1.045, 1.058, 1.039, 1.043, 1.044, 1.049]
T = [1.0, 1.6, 2.5, 3.6, 5, 7, 9, 11, 14, 20]
c = pd.read_csv(W + 'holistic8/verify/w/comb.csv'); c = c[c.case.str.contains('(PRIMARY)', regex=False)].iloc[0]; B = [3, 5, 8, 10, 12, 14, 16]
out('early', dict(T=T, hard={p: f[f.target == p].ratio.round(2).tolist() for p in ('none', 'B4C', '3He')}, caps=dict(lo=B[:-1], hi=B[1:], r=[round(c[f'r{b}'] * k, 3) for b, k in zip(B[:-1], BOUND)], e=[round(c[f'e{b}'] * k, 3) for b, k in zip(B[:-1], BOUND)])))
q = pd.read_csv(H + '/../pass2/r5/cal/early_efficiency.csv')
out('efficiency', {f'{a}_{k}': dict(lo=v.lo.tolist(), hi=v.hi.tolist(), eff=v.eff.tolist(), err=v.err.tolist()) for (a, k), v in q.groupby(['arm', 'cls'])})
