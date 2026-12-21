#!/usr/bin/env python3
"""confirm_fleet.py -- recompute Paper I v5's fleet angle resolutions (11_conclusions.tex:26) and the bow-only numbers on the
same tracks, from the per-event tables, and compare them with Paper I's json (WS1 step 1).

Paper I's numbers come from papers/paper1_v2/figs/make_angle_resolution_v2.py (ANGRES_ANGLES=map1), written to
papers/paper1_v2/figs/out/angle_resolution_v2.json on 2026-11-24 (commit 38696106):
  A  Runs 1 + 2 of the two-track re-pass, per_event.npz joined by event id to the map1 tables (angles_cv.paper_events, cv)
  B-E  the headline row's per_event.npz, angles_cv.restat(variant='cv', exclude_railed=True)
This script re-runs the same functions (imported, not copied) and also gives, on the same tracks, the bow-block angle
(variant 'p1') and, for D and E, the bow-block angle on all tracks (railed included: the footing of Paper II's tab:fleet).

    .venv/bin/python papers/paper2/update_2026-12-21/ws1_angles/confirm_fleet.py    -> results/confirm_fleet.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path[:0] = [os.path.join(REPO, 'papers', 'paper1_v2', 'figs'), os.path.join(REPO, 'rerun', 'calib', 'phimap', 'map1')]
os.environ['ANGRES_ANGLES'] = 'map1'
import make_angle_resolution_v2 as P1  # noqa: E402
import angles_cv as AC  # noqa: E402

PAPER1_JSON = os.path.join(REPO, 'papers', 'paper1_v2', 'figs', 'out', 'angle_resolution_v2.json')
QUOTED = {'A': (0.76, 0.69), 'B': (0.80, 0.90), 'C': (1.08, 1.35), 'D': (1.03, 1.15), 'E': (2.33, 2.02)}   # Paper I v5
P2_OLD = {'A': (0.99, 0.90), 'B': (1.05, 1.13), 'C': (1.26, 1.51), 'D': (1.23, 1.46), 'E': (2.41, 2.08)}  # Paper II tab:fleet
ROWS = {'B': P1.KEY_B, 'C': 'g_det6_long', 'D': 'g_det7_long', 'E': 'g_det4'}


def s68_err(d):
    d = np.asarray(d, float)
    return P1.s68(d), AC.boot_s68(d)


def main():
    ref = json.load(open(PAPER1_JSON))
    out = dict(source=os.path.relpath(PAPER1_JSON, REPO), quoted_paper1=QUOTED, paper2_old=P2_OLD, chambers={})
    A, _ = P1.load_A()
    out['chambers']['A'] = {}
    for v in 'xy':
        d = A[v]
        m, me = s68_err(d.fit - d.ref)
        b, be = s68_err(d.fit_p1 - d.ref)
        out['chambers']['A'][v] = dict(n=int(len(d)), map=m, map_err=me, bow_same=b, bow_same_err=be,
                                       frac_map_used=float(d.used.mean()), row='Runs 1+2 (two-track re-pass)')
    for ch, key in ROWS.items():
        npz = P1.B_NPZ if ch == 'B' else None
        cv = AC.restat(key, npz=npz, variant='cv', exclude_railed=True)
        p1 = AC.restat(key, npz=npz, variant='p1', exclude_railed=True)
        pa = AC.restat(key, npz=npz, variant='p1', exclude_railed=False)
        out['chambers'][ch] = {v: dict(n=cv[v]['n'], map=cv[v]['s68'], map_err=cv[v]['s68_err'], bow_same=p1[v]['s68'],
                                       bow_same_err=p1[v]['s68_err'], n_all=pa[v]['n'], bow_all=pa[v]['s68'],
                                       bow_all_err=pa[v]['s68_err'], frac_railed_left_out=1 - cv[v]['n'] / pa[v]['n'],
                                       frac_map_used=cv[v]['frac_used'], scale_map=cv[v]['scale'], row=key)
                               for v in 'xy'}
    ok = True
    for ch, e in out['chambers'].items():
        for i, v in enumerate('xy'):
            r = ref['chambers'][ch][v]['s68']
            e[v]['paper1_json'] = r
            e[v]['agrees_json_1e-9'] = abs(e[v]['map'] - r) < 1e-9
            e[v]['agrees_quoted_2dp'] = round(e[v]['map'], 2) == QUOTED[ch][i]
            ok &= e[v]['agrees_json_1e-9'] and e[v]['agrees_quoted_2dp']
            print(ch, v, f"n {e[v]['n']:6d} map {e[v]['map']:.3f}+-{e[v]['map_err']:.3f} (json {r:.4f}, quoted {QUOTED[ch][i]})"
                  f"  bow same tracks {e[v]['bow_same']:.3f}" + (f"  bow all {e[v]['bow_all']:.3f} (n {e[v]['n_all']})"
                                                                  if 'bow_all' in e[v] else ''))
    out['all_agree'] = bool(ok)
    json.dump(out, open(os.path.join(HERE, 'results', 'confirm_fleet.json'), 'w'), indent=1, default=float)
    print('all agree with Paper I:', ok)


if __name__ == '__main__':
    main()
