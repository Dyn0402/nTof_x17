#!/usr/bin/env python3
"""gap_bench_halves.py -- bench gap (duration method) in the two halves along x, to compare with gap_halves.csv at n_TOF.
The half is taken from the M3 reference position, so chamber D's badly seated X card 1 (rerun/det7_pogo) does not enter the Y view."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import gap_lines as GL, gap_methods as M
from gap_bench import O, ARM
rng = np.random.default_rng(3); rows = []
for f in sorted(O.glob('*/mx17_*/col.npz')):
    det = f.parent.name[-1]; arm = ARM[det]; c = GL.Cal(arm); c.sims = [M.sim(s) for s in sorted(glob.glob(str(M.SIM / f'q5/sim_{arm}_g*.npz')))]
    b = json.load(open(f.parent / 'calib_bundle/bundle.json')); t = pd.read_parquet(f.parent / 'bow_gate_table.parquet').reset_index(); z = np.load(f, allow_pickle=True)
    t = t[(t.n_tracks == 1) & (t.Chi2X < 1) & (t.Chi2Y < 1) & (t.NClusX == 4) & (t.NClusY == 4)]
    k = t.x_ok & (t.x_p0 > 200); off = np.median((t.x_p0 - t.ref_mesh_x)[k]); mad = np.median(np.abs((t.x_p0 - t.ref_mesh_x)[k] - off))
    print(f.parts[-3][:22], arm, 'x_p0 - ref_mesh_x', round(off, 2), 'MAD', round(mad, 2))
    for p in 'xy':
        q = pd.DataFrame(dict(acq_tag=z[f'{p}_tag'], event_id=z[f'{p}_eid'].astype(int), i=np.arange(len(z[f'{p}_eid'])), nsig=z[f'{p}_nsig'], ncl=z[f'{p}_ncl'], sat=z[f'{p}_sat']))
        m = t[t[f'{p}_ok'] & t[f'{p}_quality_ok'].astype(bool) & (t[f'{p}_n_candidates'] == 1)].merge(q, on=['acq_tag', 'event_id'])
        m = m[~m.sat.astype(bool) & (m.nsig >= 5) & (m.ncl == 1) & (m[f'tan_ref_{p}'].abs() < .5)]; x = 199.29 - (m.ref_mesh_x + off).to_numpy()
        J, W = m[f'tan_ref_{p}'].to_numpy(), m[f'{p}_tan_theta'].to_numpy() * b['v_drift'] * b['kw'][p]; S = z[f'{p}_S'][m.i.to_numpy()].astype(float)
        R = c.curves(p, J, rng)['ratio']
        for side, h in (('x<0', x < 0), ('x>0', x >= 0)):
            if arm == 'D' and p == 'x' and side == 'x>0': continue
            i = np.flatnonzero(h)
            if len(i) < 100: continue
            def g(i): v, T = GL.kappa(J[i], W[i]), c.T(S[i]); return v, T, v * T / np.polyval(R, T) / 1e3
            a = g(i); e = np.std([g(rng.choice(i, len(i))) for _ in range(30)], axis=0)
            rows.append(dict(arm=arm, row=f.parts[-3], view=p, side=side, n=len(i), v=a[0], v_err=e[0], T=a[1], T_err=e[1], gap=a[2], gap_err=e[2]))
R = pd.DataFrame(rows); print(R.round(2).to_string(index=False)); R.to_csv(HERE / 'results/gap_bench_halves.csv', index=False)
