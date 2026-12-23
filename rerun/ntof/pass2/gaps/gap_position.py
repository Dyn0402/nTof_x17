#!/usr/bin/env python3
"""gap_position.py -- column duration T_box across each chamber (all clean cosmics), and the gap in two halves along x from the two-chamber lines.
A gas difference across the chamber changes v and T in opposite directions and leaves v x T alone; a gap difference changes v x T."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import gap_lines as GL
rng = np.random.default_rng(1); vt = pd.read_parquet(GL.W / 'ntof_pass1/vt/vt_smooth.parquet'); T, H = [], []
R = pd.read_csv(HERE / 'results/gap_lines.csv').set_index(['arm', 'view'])
for arm in 'ACD':
    c = GL.Cal(arm); o = {p: [] for p in 'xy'}; v = vt[(vt.arm == arm) & (vt.trigger == 'cosmic')]; v = v if arm == 'D' else v.iloc[::4]
    for r in v.itertuples():
        f = GL.W / f'ntof_pass1/vt_npz/run_{r.run}/{r.subrun}/vt_run_{r.run}_{r.subrun}_{r.tag}_{arm}.npz'
        if not f.exists(): continue
        z = np.load(f)
        if not len(z['eid']): continue
        for p in 'xy':
            k = ~z[f'{p}_sat'].astype(bool) & (z[f'{p}_nsig'] >= 5) & (z[f'{p}_ncl'] == 1); o[p].append((z['x_cen'][k], z[f'{p}_S'][k].astype(float)))
    for p in 'xy':
        x, S = np.concatenate([q[0] for q in o[p]]), np.concatenate([q[1] for q in o[p]])
        for lo in range(0, 400, 80):
            m = (x >= lo) & (x < lo + 80)
            if m.sum() > 300: T.append(dict(arm=arm, view=p, x=199.29 - (lo + 40), n=int(m.sum()), T=c.T(S[m])))
    D = GL.load(arm)
    for p in 'xy':
        d = D[p]; q = R.loc[(arm, p)]
        for side, m in (('x<0', d['u'] < 0), ('x>0', d['u'] >= 0)):
            def g(i):
                k, t = GL.kappa(d['j'][i], d['w'][i]), c.T(d['S'][i]); return k, t, q.dur * k * t / (q.kappa * q.T_box) * np.mean(1 / d['vt']) / np.mean(1 / d['vt'][i])
            i = np.flatnonzero(m); b = np.std([g(rng.choice(i, len(i))) for _ in range(30)], axis=0); a = g(i)
            H.append(dict(arm=arm, view=p, side=side, x=np.median(d['u'][i]), n=len(i), kappa=a[0], kappa_err=b[0], T=a[1], T_err=b[1], gap=a[2], gap_err=b[2]))
T, H = pd.DataFrame(T), pd.DataFrame(H); print(T.round(0).to_string(index=False)); print(H.round(3).to_string(index=False))
T.to_csv(HERE / 'results/column_by_x.csv', index=False); H.to_csv(HERE / 'results/gap_halves.csv', index=False)
