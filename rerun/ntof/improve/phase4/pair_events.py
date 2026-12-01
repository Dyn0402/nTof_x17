#!/usr/bin/env python3
"""pair_events.py -- the two-track events a phase-4 configuration adds, against those of ref (floor30 on D).

    python pair_events.py <dir with <cfg>/final and ref/final> <cfg> [out.csv]

A pair event has two or more gated tracks in one chamber.  Per chamber and time-of-flight window it counts the pair
events of ref, of the configuration, and the NEW ones (in the configuration, not in ref), with two quality proxies for
each group: the fraction whose own wall fired, and the fraction in which at least two tracks point at the source
(dca_source_mm < 45 mm, track_quality.R2).  A group of fake second tracks would point at the source less often.
"""
import sys, glob, os
import numpy as np, pandas as pd, pyarrow.parquet as pq
X, CFG = sys.argv[1], sys.argv[2]
COLS = ['tag', 'arm', 'event_id', 'gated', 't_since_flash_ns', 'wall_A', 'wall_C', 'wall_D', 'dca_source_mm']
def read(c):
    parts = []
    for f in sorted(glob.glob(f'{X}/{c}/final/tracks_run_*.parquet')):
        if 'cos' in os.path.basename(f):
            continue
        t = pq.read_table(f, columns=COLS, filters=[('gated', '=', True)]).to_pandas()
        t['sub'] = os.path.basename(f)[11:-8]
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    t['ms'] = t.t_since_flash_ns.astype(float) / 1e6
    t['wall'] = False
    for a in 'ACD':
        m = t.arm == a
        t.loc[m, 'wall'] = t.loc[m, f'wall_{a}'].astype('boolean').fillna(False).astype(bool)
    t['pt'] = t.dca_source_mm.astype(float) < 45
    return t
def events(t):
    g = t.groupby(['sub', 'tag', 'arm', 'event_id']).agg(n=('pt', 'size'), npt=('pt', 'sum'), wall=('wall', 'any'), ms=('ms', 'first'))
    return g[g.n >= 2]
c, r = events(read(CFG)), events(read('ref'))
new = c.loc[c.index.difference(r.index)]
rows = []
print(f"{CFG}: pair events (beam sub-runs).  wall = own wall fired; 2pt = at least two tracks within 45 mm of the source")
print(f"{'arm':3s} {'ToF ms':>7} {'ref':>6} {'wall':>5} {'2pt':>5} | {'cfg':>6} {'wall':>5} {'2pt':>5} | {'new':>5} {'wall':>5} {'2pt':>5}")
for arm in 'ACD':
    for lo, hi in ((1, 12), (12, 20), (20, 30), (30, 75)):
        s = lambda e: e[(e.index.get_level_values('arm') == arm) & (e.ms >= lo) & (e.ms < hi)]
        q = lambda e: (len(e), e.wall.mean() if len(e) else np.nan, (e.npt >= 2).mean() if len(e) else np.nan)
        a, b, n = q(s(r)), q(s(c)), q(s(new))
        print(f"{arm:3s} {lo:>3}-{hi:<3} {a[0]:>6} {a[1]:>5.2f} {a[2]:>5.2f} | {b[0]:>6} {b[1]:>5.2f} {b[2]:>5.2f} | {n[0]:>5} {n[1]:>5.2f} {n[2]:>5.2f}")
        rows.append(dict(cfg=CFG, arm=arm, lo=lo, hi=hi, n_ref=a[0], wall_ref=a[1], pt2_ref=a[2], n_cfg=b[0], wall_cfg=b[1],
                         pt2_cfg=b[2], n_new=n[0], wall_new=n[1], pt2_new=n[2]))
if len(sys.argv) > 3:
    pd.DataFrame(rows).to_csv(sys.argv[3], mode='a', index=False, header=not os.path.exists(sys.argv[3]))
