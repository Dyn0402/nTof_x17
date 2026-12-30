"""beam_extract.py -- late tracks of the beam runs that do NOT point to the capsule, with the scintillators of the chamber's own
arm and of the opposite arm.

These are the candidates for cosmic muons during the beam.  A, C, D: the r5 tangents.  B: the per-pulse velocity tangents b_tanx,
b_tany (classes I-IV).  One track per arm and event.  Kept if the line misses the beam axis by more than AXIS_MIN mm.
muons.py uses them to calibrate the position along the wall bars.
Output: $WORK_DATA/ntof_arm_b/beam/<run>.parquet and beam_all.parquet, one row per track; near-arm hits are plain hit columns, far-arm hits have the prefix f_.

    python -m ntof_scint_stack.arm_b.beam_extract --jobs 3
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ntof_scint_stack.arm_b.common import ARMS, GEOM, OPP, OUT, R5, SLIM
from ntof_scint_stack.extract import hit_columns, hw_trigger, read_hits, wide_hits

MS_MIN = 20.0
AXIS_MIN = 40.0
COLS = ['event_id', 'arm', 'track_id', 'gated', 'x_quality_ok', 'y_quality_ok', 'x_local', 'y_local', 'tanx', 'tany',
        't_since_flash_ns', 'b_tanx', 'b_tany', 'b_quality', 'b_clean', 'b_v_state', 'b_box', 'corner_fake', 'd_early',
        'q_total', 'chi2dof_x', 'chi2dof_y', 'x_t0', 'y_t0', 'tan_raw_x_frozen', 'tan_raw_y_frozen']


def one(f):
    run, sub = f.stem.replace('tracks_', '').split('_stat')
    sub = 'stat' + sub
    if not (SLIM / f'ntof_hits_{run}_{sub}.parquet').exists():
        return None, 0
    t = pd.read_parquet(f, columns=COLS)
    t['ms'] = t.t_since_flash_ns / 1e6
    t = t[(t.ms > MS_MIN) & t.x_quality_ok.fillna(False).astype(bool) & t.y_quality_ok.fillna(False).astype(bool)].copy()
    b = t.arm == 'B'
    t['n_arm'] = t.groupby(['event_id', 'arm']).event_id.transform('size')
    t['tu'], t['tv'] = np.where(b, t.b_tanx, t.tanx), np.where(b, t.b_tany, t.tany)
    good = np.where(b, t.b_quality.astype('string').isin(['I', 'II', 'III', 'IV']) & t.b_clean.astype('boolean').fillna(False),
                    t.gated.astype('boolean').fillna(False)).astype(bool)
    n_all = t[good].groupby('arm').size().to_dict()
    t = t[good & (t.n_arm == 1)]
    u = t.x_local + t.arm.map({a: GEOM[a]['u_mm'] for a in ARMS})
    # horizontal distance of the line from the beam axis: at the arm's normal coordinate w the line has u = u0 + tu (w - w_strip)
    u_axis = u - t.tu * t.arm.map({a: GEOM[a]['w_strip'] for a in ARMS})
    t['axis_mm'] = u_axis / np.hypot(1, t.tu)
    t['u_mm'], t['v_mm'] = u, t.y_local
    # the opposite chamber's position in the same event (any good fit, no angle needed)
    T0 = pd.read_parquet(f, columns=['event_id', 'arm', 'x_local', 'y_local', 'x_quality_ok', 'y_quality_ok', 'q_total'])
    T0 = T0[T0.x_quality_ok.fillna(False).astype(bool) & T0.y_quality_ok.fillna(False).astype(bool)]
    T0 = T0[~T0.duplicated(['event_id', 'arm'], keep=False)]
    t = t[t.axis_mm.abs() > AXIS_MIN].copy()
    t['far'] = t.arm.map(OPP)
    t = t.merge(T0.rename(columns=dict(arm='far', x_local='f_x_local', y_local='f_y_local', q_total='f_q')).drop(columns=['x_quality_ok', 'y_quality_ok']),
                on=['event_id', 'far'], how='left')
    h = read_hits(SLIM, run, sub)
    h = h[h.eventId.isin(t.event_id)]
    for w in ('on', 'off'):
        W = wide_hits(h, w).rename(columns={'eventId': 'event_id'})
        if w == 'on':
            hw = hw_trigger(W)
        t = t.merge(W, on=['event_id', 'arm'], how='left')
        t = t.merge(W.rename(columns={c: 'f_' + c for c in hit_columns(w)}).rename(columns={'arm': 'far'}), on=['event_id', 'far'], how='left')
    t = t.merge(hw, on='event_id', how='left')
    t['run'], t['subrun'] = run, sub
    return t, n_all


def run_all(run):
    p, n = [], {}
    for f in sorted(R5.glob(f'tracks_{run}_stat*.parquet')):
        t, k = one(f)
        if t is None:
            continue
        p.append(t)
        for a in k:
            n[a] = n.get(a, 0) + k[a]
    if p:
        d = pd.concat(p, ignore_index=True)
        for c in d.columns:
            if d[c].dtype == 'float64':
                d[c] = d[c].astype('float32')
        d.to_parquet(OUT / 'beam' / f'{run}.parquet', index=False)
        return run, len(d), n
    return run, 0, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--runs', default='')
    a = ap.parse_args()
    (OUT / 'beam').mkdir(parents=True, exist_ok=True)
    runs = a.runs.split(',') if a.runs else sorted({'run_' + p.name.split('_')[2] for p in R5.glob('tracks_run_*_stat*.parquet')}, key=lambda s: int(s[4:]))
    tot = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(run_all, runs):
            print(*r, flush=True)
            tot.append(dict(run=r[0], kept=r[1], **r[2]))
    pd.DataFrame(tot).to_csv(OUT / 'beam_counts.csv', index=False)
    pd.concat([pd.read_parquet(OUT / 'beam' / f'{r}.parquet') for r in runs if (OUT / 'beam' / f'{r}.parquet').exists()], ignore_index=True).to_parquet(OUT / 'beam_all.parquet', index=False)


if __name__ == '__main__':
    sys.exit(main())
