#!/usr/bin/env python3
"""d_gates.py -- chamber D of a phase-4 configuration against ref on the three gates (CAMPAIGN.md section 6, osc).

    python d_gates.py <dir with <cfg>/final and ref/final> <cfg> [out.csv]

compare.py judges `gated` only.  More hot channels raise the censored fraction by construction, so osc is judged on
gated_uncensored and gated_precut as well.  Events are matched by (sub-run, tag, event_id); per time-of-flight window
it prints the gated tracks of each set, their wall fraction, the events only one set has and how many of those are
wall-confirmed.  With out.csv the rows are appended to it (results/d_gates.csv is the report's source).
"""
import sys, glob, os
import numpy as np, pandas as pd, pyarrow.parquet as pq
X = sys.argv[1]
COLS = ['tag', 'arm', 'event_id', 'gated', 'gated_uncensored', 'gated_precut', 't_since_flash_ns', 'wall_D',
        'censored_window', 'd_faint']
def read(c):
    parts = []
    for f in sorted(glob.glob(f'{X}/{c}/final/tracks_run_*.parquet')):
        names = pq.read_schema(f).names
        t = pq.read_table(f, columns=[k for k in COLS if k in names], filters=[('arm', '=', 'D')]).to_pandas()
        t['sub'] = os.path.basename(f)[11:-8]
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    for k in ('gated', 'gated_uncensored', 'gated_precut', 'wall_D', 'censored_window', 'd_faint'):
        t[k] = t[k].astype('boolean').fillna(False).astype(bool)
    t['ms'] = t.t_since_flash_ns.astype(float) / 1e6
    return t
o, r = read(sys.argv[2]), read('ref')
acq = set(map(tuple, o[['sub', 'tag']].drop_duplicates().to_numpy()))
r = r[[k in acq for k in zip(r['sub'], r['tag'])]]
print(sys.argv[2], 'D rows', len(o), 'ref', len(r))
rows = []
KEY = ['sub', 'tag', 'event_id']
for gate in ('gated', 'gated_uncensored', 'gated_precut'):
    print(f'--- {gate}')
    print(f"{'ToF ms':>8} {'cfg':>6} {'ref':>6} {'wall cfg':>8} {'wall ref':>8} {'ev both':>7} {'ev onlyC':>8} {'wall':>5} {'ev onlyR':>8} {'wall':>5} {'wall-conf lost':>14} {'gained':>6}")
    for lo, hi in ((1, 12), (12, 20), (20, 30), (30, 75), (16, 75)):
        a = o[o[gate] & (o.ms >= lo) & (o.ms < hi)]; b = r[r[gate] & (r.ms >= lo) & (r.ms < hi)]
        ea = a.groupby(KEY).wall_D.any(); eb = b.groupby(KEY).wall_D.any()
        both = ea.index.intersection(eb.index); oc = ea.index.difference(eb.index); orr = eb.index.difference(ea.index)
        print(f"{lo:>3}-{hi:<4} {len(a):>6} {len(b):>6} {a.wall_D.mean():>8.3f} {b.wall_D.mean():>8.3f} {len(both):>7} "
              f"{len(oc):>8} {ea[oc].mean() if len(oc) else float('nan'):>5.2f} {len(orr):>8} {eb[orr].mean() if len(orr) else float('nan'):>5.2f} "
              f"{int(eb[orr].sum()):>14} {int(ea[oc].sum()):>6}")
        rows.append(dict(cfg=sys.argv[2], gate=gate, lo=lo, hi=hi, n_cfg=len(a), n_ref=len(b), wall_cfg=a.wall_D.mean(),
                         wall_ref=b.wall_D.mean(), ev_both=len(both), ev_only_cfg=len(oc),
                         wall_only_cfg=ea[oc].mean() if len(oc) else np.nan, ev_only_ref=len(orr),
                         wall_only_ref=eb[orr].mean() if len(orr) else np.nan, wallconf_lost=int(eb[orr].sum()),
                         wallconf_gained=int(ea[oc].sum())))
if len(sys.argv) > 3:
    pd.DataFrame(rows).to_csv(sys.argv[3], mode='a', index=False, header=not os.path.exists(sys.argv[3]))
