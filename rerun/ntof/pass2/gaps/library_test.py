#!/usr/bin/env python3
"""library_test.py -- Geant4 test (cluster 4887233): 10 x 1e7 neutrons with the bench gaps and with the earlier (retired) in-situ gaps.
Reads the reduced tables (reduce_gap_wall.py, copied from EOS) -> results/library_test.csv.  Errors: scatter of the ten files."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; W = Path('/media/ucla/work/ntof_pass2/gaps/libtest')
ARM = {0: 'D', 1: 'B', 2: 'A', 3: 'C'}; GAP = {'bench': dict(D=29.4, B=31.4, A=28.4, C=29.4), 'insitu': dict(D=25.8, B=31.4, A=26.6, C=27.7)}
rows = []
for s in GAP:
    for i in range(10):
        d = pd.read_parquet(W / f'{s}_{i}.parquet')
        for k, a in ARM.items():
            g = d[d.arm == k]; full = g[(g.w_hi - g.w_lo) > .95 * GAP[s][a]]; wall = full[full.u_wall.notna()]
            rows.append(dict(set=s, i=i, arm=a, w_lo=g.w_lo.quantile(.001), w_hi=g.w_hi.quantile(.999), tracks=len(g), full=len(full), wall=len(wall), share=len(wall) / len(full), edep=wall.edep_gap.median() / 1e3))
R = pd.DataFrame(rows); print(R.groupby(['arm', 'set'])[['w_lo', 'w_hi', 'tracks', 'full', 'wall']].mean().round(2)); out = []
for q, n in (('full', 'tracks through the full gap, per 1e7 neutrons'), ('wall', 'of these, reaching the scintillators, per 1e7 neutrons'), ('share', 'share reaching the scintillators'), ('edep', 'median energy in the gap (keV)')):
    for a in 'ACDB':
        b, c = (R[(R.arm == a) & (R.set == s)][q] for s in ('bench', 'insitu')); r = c.mean() / b.mean()
        out.append(dict(quantity=n, arm=a, bench=b.mean(), insitu=c.mean(), ratio=r, ratio_err=r * np.hypot(b.std() / b.mean(), c.std() / c.mean()) / 10**.5))
O = pd.DataFrame(out); print(O.round(3).to_string(index=False)); O.to_csv(HERE / 'results/library_test.csv', index=False)
