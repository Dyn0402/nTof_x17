#!/usr/bin/env python3
"""event_display_map1.py -- the §3 event display (fig:event_waveforms) on the footing of the per-mounting angle map (WS1 step 4).

1. The fit angle of the displayed event (Run 1, event 6693) in four conversions: the figure's own (no bow, no map, from
   figs/out/event_waveforms.json), the pass-1 bow block, the map1 production angle and the map1 cross-validated angle.
2. The selection rule of figs/make_event_waveforms.py re-applied with d = tan_map(cv) - tan_ref instead of tan_W - tan_ref:
   does the rule still pick event 6693?  (Same candidates, same r = hit slope / reference slope, same no-censor check.)

    WORK_DATA=/media/ucla/work .venv/bin/python papers/paper2/update_2026-12-21/ws1_angles/event_display_map1.py
Writes results/event_display_map1.json here.
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path[:0] = [os.path.join(REPO, 'papers', 'paper2', 'figs'), os.path.join(REPO, 'rerun', 'calib', 'phimap', 'map1')]
import make_event_waveforms as MEW  # noqa: E402
import angles_cv as AC  # noqa: E402

KEYS = {'Run 1': 'sat_det3', 'Run 2': 'c26__mx17_det3_p2_det1_overnight_6-27-26__long_run_p2_det1_sanity_check__mx17_3'}
EID = 6693


def deg(t):
    return float(np.degrees(np.arctan(t)))


def main():
    fig = json.load(open(os.path.join(REPO, 'papers', 'paper2', 'figs', 'out', 'event_waveforms.json')))
    A1 = AC.row_angles(KEYS['Run 1'])
    r = A1.loc[EID]
    out = dict(event=dict(run='Run 1', event_id=EID), angles_deg={})
    for v in 'xy':
        out['angles_deg'][v] = dict(reference=fig['views'][v]['angle_ref_deg'], hits=fig['views'][v]['angle_hits_deg'],
                                    fit_no_map_figure=fig['views'][v]['angle_fit_deg'], fit_bow_block=deg(r[f'{v}_p1']),
                                    fit_map_prod=deg(r[f'{v}_prod']), fit_map_cv=deg(r[f'{v}_cv']),
                                    map_used=bool(r[f'{v}_used']))
    # the rule on the map footing: swap tan_W for the map1 cv tangent in choose()
    meta = pickle.load(open(os.path.join(MEW.WD, 'windows', 'sat_det3_p0of4.pkl'), 'rb'))['meta']
    ranked0, X, Y, stat0 = MEW.choose(meta)
    maps = {run: AC.row_angles(k) for run, k in KEYS.items()}
    orig_read = pd.read_parquet

    def read_map(path, *a, **kw):            # inject the map angle as tan_W into the tiers tables choose() reads
        t = orig_read(path, *a, **kw)
        run = 'Run 1' if '/tiers_sat_det3_' in path else 'Run 2'
        A = maps[run]
        t = t.copy()
        for v in 'xy':
            m = (t.view == v).to_numpy()
            t.loc[m, 'tan_W'] = A[f'{v}_cv'].reindex(t.event_id[m].to_numpy()).to_numpy()
        return t
    MEW.pd.read_parquet = read_map
    try:
        ranked1, X1, Y1, stat1 = MEW.choose(meta)
    finally:
        MEW.pd.read_parquet = orig_read
    key_of = dict(MEW.RUNS)
    picks = {}
    for lab, ranked in (('no_map', ranked0), ('map_cv', ranked1)):
        for (run, eid), sc in ranked[:50]:
            P = MEW.find_planes(key_of[run], int(eid))
            if all(len(P.get(vw, [])) == 1 and not np.any(P[vw][0]['censor']) for vw in 'xy'):
                picks[lab] = dict(run=run, event_id=int(eid), score=sc)
                break
        rank_6693 = [i for i, ((run, eid), _) in enumerate(ranked) if run == 'Run 1' and int(eid) == EID]
        picks[lab]['rank_of_6693'] = rank_6693[0] if rank_6693 else None
    out['selection'] = dict(n_candidates=[len(ranked0), len(ranked1)], picks=picks,
                            stat_no_map=stat0, stat_map_cv=stat1)
    json.dump(out, open(os.path.join(HERE, 'results', 'event_display_map1.json'), 'w'), indent=1, default=float)
    print(json.dumps(out['angles_deg'], indent=1))
    print(picks)


if __name__ == '__main__':
    main()
