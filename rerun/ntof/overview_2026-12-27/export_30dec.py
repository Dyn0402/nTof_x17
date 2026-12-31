"""export_30dec.py -- tables of rounds 5 and 8 behind the page of 30 December -> data/early.json, and a fresh data/efficiency.json (early_efficiency.csv of 30 December). Plain CSV reading, no fits.
early.json: hard = data / Geant4 of the 3-7 MeV pulses per time bin (holistic5/slow/final.csv, lead at the beam edge); caps = capsule capture tracks, data / Geant4 (holistic8/verify/w/comb.csv, primary case)."""
import json, os
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/'
def out(n, d): json.dump(d, open(f'{H}/data/{n}.json', 'w'), separators=(',', ':')); print(n, json.dumps(d)[:900])
f = pd.read_csv(W + 'holistic5/slow/final.csv'); f = f[(f.edge == 'lead') & (f.win == 'hard')].set_index('per')
T = [1.0, 1.6, 2.4, 3.6, 5, 7, 9, 11, 14, 20]  # holistic5/slow/delay.py: T
c = pd.read_csv(W + 'holistic8/verify/w/comb.csv'); c = c[c.case.str.contains('(PRIMARY)', regex=False)].iloc[0]; B = [3, 5, 8, 10, 12, 14, 16]
out('early', dict(T=T, hard={p: [float(x) for x in f.bins[p].split()] for p in ('none', 'B4C', '3He')}, caps=dict(lo=B[:-1], hi=B[1:], r=[round(c[f'r{b}'], 3) for b in B[:-1]], e=[round(c[f'e{b}'], 3) for b in B[:-1]])))
q = pd.read_csv(H + '/../pass2/r5/cal/early_efficiency.csv')
out('efficiency', {f'{a}_{k}': dict(lo=v.lo.tolist(), hi=v.hi.tolist(), eff=v.eff.tolist(), err=v.err.tolist()) for (a, k), v in q.groupby(['arm', 'cls'])})
