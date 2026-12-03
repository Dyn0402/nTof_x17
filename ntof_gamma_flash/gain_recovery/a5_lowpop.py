"""a5_lowpop.py -- what is the low-charge population (x = q/q_ref < 0.5) that dominates the first few ms?

For each chamber (A, C) and pulse type: its median x, the width (std of log10 x), median number of strips, median |tan| and
the late-time (40-76 ms) values of the same for the genuine population; plus the time t50 at which the median of x
over all tracks crosses 0.5 (log-linear interpolation of results/q_vs_t_<arm>.csv).  Writes results/lowpop.csv, results/t50.csv.
    ../../.venv/bin/python a5_lowpop.py
"""
import numpy as np, pandas as pd
import common as C
d = pd.read_parquet(f'{C.SAG}/pop_norm.parquet', columns=['arm', 'pt', 'tms', 'lx', 'nx', 'ny', 'tanx', 'tany'])
rows = []
for arm in 'ACD':
    for pt in (0, 1):
        s = d[(d.arm == arm) & (d.pt == pt)]
        for nm, m in (('early_low (t<8, x<0.5)', (s.tms < 8) & (s.lx < np.log10(0.5))), ('early_high (t<8, x>=0.5)', (s.tms < 8) & (s.lx >= np.log10(0.5))),
                      ('late (t>40)', s.tms > 40)):
            q = s[m]
            rows.append(dict(arm=arm, pt='ded' if pt else 'par', group=nm, n=len(q), median_x=10 ** q.lx.median(), std_log10x=q.lx.std(),
                             median_nstrips=(q.nx + q.ny).median(), median_abs_tanx=q.tanx.abs().median(), median_abs_tany=q.tany.abs().median()))
r = pd.DataFrame(rows); r.to_csv(f'{C.RES}/lowpop.csv', index=False)
print(r.round(3).to_string())
t50 = []
for arm in 'ACD':
    t = pd.read_csv(f'{C.RES}/q_vs_t_{arm}.csv')
    for pt in ('par', 'ded'):
        q = t[t.pt == pt]; x, y = np.log(q.t_mid.to_numpy()), q.median_x.to_numpy()
        i = np.where((y[:-1] < 0.5) & (y[1:] >= 0.5))[0]
        i = i[-1] if len(i) else None
        t50.append(dict(arm=arm, pt=pt, t50_ms=float(np.exp(x[i] + (0.5 - y[i]) / (y[i + 1] - y[i]) * (x[i + 1] - x[i]))) if i is not None else np.nan))
t50 = pd.DataFrame(t50); t50.to_csv(f'{C.RES}/t50.csv', index=False); print(t50.round(2))
