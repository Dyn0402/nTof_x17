"""run_row.py <row>... -- select() on whole rows -> cand_<row>.parquet (points), pairs_<row>.parquet (all pairs), and the counting table rows.csv"""
import sys, numpy as np, pandas as pd, cuts as C, os
O = C.W + '/select/'; B = [.05, .25, .35, .60, .80, 1.4]
for row in sys.argv[1:]:
    c, p, r = C.select(row); c.to_parquet(O + f'cand_{row}.parquet'); p.to_parquet(O + f'pairs_{row}.parquet'); d = C.load(row); nm = len(r['mu_all']); m = c[c.mu]; h = np.histogram(m.E, B)[0]
    p[p.fid].groupby('event_id').size(); print(row, 'events', d.event_id.nunique(), 'clean', C.clean(d).event_id.nunique(), 'muons', nm, 'points', len(c), 'with muon', len(m), 'sat', m.sat.mean().round(2), 'ref', {k: np.round(r[k], 3) for k in ('ds', 'dp', 'asym', 'Q', 'n_single')})
    print('  E', np.histogram(m.E, np.arange(0, 2.05, .1))[0], 'no muon', np.histogram(c[~c.mu].E, np.arange(0, 2.05, .1))[0]); print('  per 1e5 muons', dict(zip([f'{a}-{b}' for a, b in zip(B, B[1:])], (h / nm * 1e5).round(0))))
    print('  r', np.histogram(m.r, np.arange(0, 300, 20))[0], 't0', np.histogram(m.t0_x, np.arange(0, 33, 2))[0])
