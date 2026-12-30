"""cosmic_hits.py -- every run_149 beam-off trigger that has a match on the n_TOF clock, with the scintillators of ALL four arms.

mip_sample.build_cosmic keeps, for a track in arm X, only the hits of arm X.  To test arm B with a muon that another
chamber measured we need the hits of B in every event, so this writes one row per (trigger, arm).  Windows, time centring
(per tree and per triggering arm) and column names are those of mip_sample; its functions are used unchanged.
Output: $WORK_DATA/ntof_arm_b/cosmic_hits.parquet

    python -m ntof_scint_stack.arm_b.cosmic_hits
"""
import numpy as np
import pandas as pd

from ntof_calorimetry import mip_sample as MS
from ntof_scint_stack.arm_b.common import OUT, ARMS
from ntof_scint_stack.extract import hit_columns

PRE = {'WAL': {n: f'w{n}' for n in range(1, 9)}, 'PSS': {1: 'p1', 2: 'p2'}, 'LIQ': {1: 'l'}}


def main():
    subs = sorted({f.name.split('run_149_')[1].rsplit('_', 1)[0] for f in MS.CM.OUT.glob('pairs_run_149_*.csv')})
    trig, H = [], {(f, a): [] for f in PRE for a in ARMS}
    for sub in subs:
        t = MS.CWS.matched_triggers(sub)
        if not len(t):
            continue
        t['subrun'] = sub
        trig.append(t[['subrun', 'event_id', 'ntof_arm', 'ntof', 'bunch', 'tof']])
        for (f, a), v in H.items():
            v.append(MS._hits(t, f'{f}{a}').assign(subrun=sub))
    T = pd.concat(trig, ignore_index=True)
    T['eid'] = np.arange(len(T))
    out = []
    for a in ARMS:
        W, pk = [], {}
        for f in PRE:
            h = pd.concat(H[f, a], ignore_index=True)
            pk[f] = {ta: MS._peak(g.dt.to_numpy()) for ta, g in h.groupby('trig_arm')}
            rel = pk[f][a] - pk['WAL'][a]
            h = h.merge(T[['subrun', 'event_id', 'eid']], on=['subrun', 'event_id']).drop(columns='event_id').rename(columns={'eid': 'event_id'})
            c = h.trig_arm.map(lambda x: pk['WAL'].get(x, np.nan) + rel)
            W += [MS._wide(h, PRE[f], w, c) for w in ('on', 'off')]
        print(a, {f: {k: round(v, 1) for k, v in p.items()} for f, p in pk.items()}, flush=True)
        W = pd.concat(W, axis=1).reindex(T.eid)
        W = W.reindex(columns=hit_columns('on') + hit_columns('off')).astype('float32').reset_index(drop=True)
        out.append(pd.concat([T, W], axis=1).assign(arm=a))
    D = pd.concat(out, ignore_index=True)
    D.to_parquet(OUT / 'cosmic_hits.parquet', index=False)
    print(len(T), 'matched triggers;', T.ntof_arm.value_counts().to_dict())


if __name__ == '__main__':
    main()
