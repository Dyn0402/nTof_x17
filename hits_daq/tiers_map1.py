#!/usr/bin/env python3
"""tiers_map1.py -- chamber A rows of the tiers table (tab:tiers) on the footing of the per-mounting angle map (WS1, 2026-12-21).

The tiers table scores W with the conversion tan = (1e3 w - w0) / (kw v): no bow correction and no map (tiers.py). Paper I
quotes chamber A with the per-mounting map of the drift direction (map1, 2026-11-24), cross-validated in five time blocks.
This script scores the SAME planes of the table (results/ana1106_tiers_*, results/ana1106_h2c_*) with:

  W, map          the map1 angle of the event, the cross-validated value Paper I quotes (rerun/calib/phimap/map1/angles_cv.py
                  row_angles 'cv'); joined by event id; the production (in-sample) map angle is scored too ('W_map_prod')
  W, bow block    the pass-1 angle with the quadratic bow correction alone (map1 table x/y_tan_pass1)
  H0 + map corr,  INDICATIVE only: the hit line and H2c with the per-plane geometric correction of the map added,
  H2c + map corr  corr = tan_map(cv) - tan_W. The map was fitted on W residuals, so this is an approximation.

The reproduction of the table's own W, H0 and H2c numbers (tan_W, tiers.cv_fit, tan_h2c_dream) is checked against the
results jsons first (assert, 1e-9).  Scores: tiers.score (s68 over |d| <= 5 deg, in5, steep).

Inputs: $WORK_DATA/paper2_hits/eos_tables/tiers_{sat,p2}_det3_p*.parquet (EOS x17rerun/hits_daq/results),
        $WORK_DATA/paper2_update/ws1/h2c/h2c_{sat,p2}_det3_*.parquet (same EOS folder, papers/paper2/update_2026-12-21/
        ws1_angles/fetch_h2c.py), map1 tables under $PHIMAP_JOB (default /media/ucla/work/claude-jobs/d006ab29).

    ../../../.venv/bin/python tiers_map1.py        -> results/tiers_map1_det3.json (read by make_tiers_table.py)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [HERE, os.path.join(REPO, 'rerun', 'calib', 'phimap', 'map1')]
import tiers as TI  # noqa: E402
import angles_cv as AC  # noqa: E402

WD = os.environ.get('WORK_DATA', '/media/ucla/work')
TIERS = os.path.join(WD, 'paper2_hits', 'eos_tables')
H2C = os.path.join(WD, 'paper2_update', 'ws1', 'h2c')
KEY = {'sat': 'sat_det3', 'p2': 'c26__mx17_det3_p2_det1_overnight_6-27-26__long_run_p2_det1_sanity_check__mx17_3'}
OUT = os.path.join(HERE, 'results', 'tiers_map1_det3.json')


def close(a, b):
    return all(abs(a[k] - b[k]) < 1e-9 for k in ('s68', 'steep', 'frac_in5') if a[k] is not None)


def run_one(run):
    ref_t = json.load(open(os.path.join(HERE, 'results', f'ana1106_tiers_{run}_det3.json')))['views']
    ref_h = json.load(open(os.path.join(HERE, 'results', f'ana1106_h2c_{run}_det3.json')))
    T = pd.concat([pd.read_parquet(f, columns=['event_id', 'view', 'tan_ref', 'tan_W', 'u_dream'])
                   for f in sorted(glob.glob(os.path.join(TIERS, f'tiers_{run}_det3_p*.parquet')))], ignore_index=True)
    H = pd.concat([pd.read_parquet(f, columns=['event_id', 'view', 'tan_ref', 'tan_W', 'tan_h2c_dream'])
                   for f in sorted(glob.glob(os.path.join(H2C, f'h2c_{run}_det3_*.parquet')))], ignore_index=True)
    A = AC.row_angles(KEY[run])
    out = {}
    for v in 'xy':
        t = T[T.view == v].reset_index(drop=True)
        tr = t.tan_ref.to_numpy(float)
        eid = t.event_id.to_numpy()
        # reproduce the table's W and H0 on its own planes
        sW = TI.score(t.tan_W.to_numpy(float), tr)['all']
        h0 = TI.cv_fit(t.u_dream.to_numpy(float), tr, eid, 'H0')
        sH0 = TI.score(h0, tr)['all']
        assert close(sW, ref_t[v]['W']['score']['all']), (run, v, 'W')
        assert close(sH0, ref_t[v]['tiers']['V0_dream']['H0']['all']), (run, v, 'H0')
        j = A.reindex(eid)
        n_miss = int(j[f'{v}_cv'].isna().sum())
        cv, prod, p1 = (j[f'{v}_{c}'].to_numpy(float) for c in ('cv', 'prod', 'p1'))
        corr = cv - t.tan_W.to_numpy(float)
        o = dict(n=int(len(t)), n_without_map_angle=n_miss, frac_map_used=float(j[f'{v}_used'].fillna(False).mean()),
                 W=sW, H0=sH0, W_map=TI.score(cv, tr)['all'], W_map_prod=TI.score(prod, tr)['all'],
                 W_bow_block=TI.score(p1, tr)['all'], H0_plus_map_corr=TI.score(h0 + corr, tr)['all'])
        # H2c: its own table (same planes as the tiers table: make_tiers_table asserts the W n)
        g = H[H.view == v].drop_duplicates('event_id').reset_index(drop=True)
        trh = g.tan_ref.to_numpy(float)
        sH2c = TI.score(g.tan_h2c_dream.to_numpy(float), trh)['all']
        assert close(sH2c, ref_h[f'{run}_det3/{v}']['H2c']), (run, v, 'H2c')
        jh = A.reindex(g.event_id.to_numpy())
        corr_h = jh[f'{v}_cv'].to_numpy(float) - g.tan_W.to_numpy(float)
        o['H2c'] = sH2c
        o['H2c_plus_map_corr'] = TI.score(g.tan_h2c_dream.to_numpy(float) + corr_h, trh)['all']
        o['W_map_on_h2c_planes'] = TI.score(jh[f'{v}_cv'].to_numpy(float), trh)['all']
        out[v] = o
        print(run, v, 'n', len(t), 'miss', n_miss, '| W', round(sW['s68'], 3), '-> map', round(o['W_map']['s68'], 3),
              f"in5 {o['W_map']['frac_in5']:.3f} steep {o['W_map']['steep']:+.3f}", '| bow', round(o['W_bow_block']['s68'], 3),
              '| H0', round(sH0['s68'], 3), '->', round(o['H0_plus_map_corr']['s68'], 3),
              '| H2c', round(sH2c['s68'], 3), '->', round(o['H2c_plus_map_corr']['s68'], 3),
              f"in5 {o['H2c_plus_map_corr']['frac_in5']:.3f}")
    return out


def main():
    res = dict(definition='tiers.score on the planes of tab:tiers; W_map = map1 cross-validated angle (angles_cv cv), '
                          'W_bow_block = pass-1 x/y_tan_pass1; *_plus_map_corr = tier + (tan_map_cv - tan_W), indicative',
               inputs=dict(tiers=TIERS, h2c=H2C, map1=AC.MAP1, map1_final=AC.FINAL, keys=KEY))
    for run in ('sat', 'p2'):
        res[run] = run_one(run)
    json.dump(res, open(OUT, 'w'), indent=1, default=float)
    print('wrote', os.path.relpath(OUT))


if __name__ == '__main__':
    main()
