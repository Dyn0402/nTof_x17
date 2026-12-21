#!/usr/bin/env python3
"""analyze_map1.py [--arm map|map_all|map40|old_same] [--out ...] -- the §5 budget (../analyze.py) on the map1 angles.

Same frames, same ig sample, same ladder, same toys as ../analyze.py (results/floor_budget.json, 2026-10-31).  Only the angle
changes: the frame's d_vt (pass-1 v(t) arm) is replaced by the map1 five-time-block cross-validated angle
(rerun/calib/phimap/map1/angles_cv.py row_angles, column <v>_cv), joined on event_id (exact: its <v>_p1 equals the frame's
pass-1 tangent on every event).  Arms:
  map       events where the map is used (inside the 30 mm map domain), railed D/E tracks out; run line removed, NO 40 mm cells
            (the map replaces them).  This is the headline arm.
  map_all   all ig events (cv where the map is used, pass 1 elsewhere, as Paper I quotes), railed D/E out; no cells
  map40     as map, plus the cross-validated 2D 40 mm cells on top (the old step), to show they add nothing
  old_same  the 10-31 convention (d_vt, line + 40 mm cells) on the events of the map arm: the paired 'before'
Inputs: frames $FLOOR_FRAMES (EOS x17rerun/paper1_floor/frames, copied to $WORK_DATA/paper2_update/ws2/frames);
map1 $PHIMAP_JOB/map1 (default /media/ucla/work/claude-jobs/d006ab29).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FLOOR = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(FLOOR, '..', '..'))
os.environ.setdefault('FLOOR_FRAMES', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws2',
                                                   'frames'))
sys.path[:0] = [FLOOR, os.path.join(REPO, 'rerun', 'calib', 'phimap', 'map1')]
import floorlib as C  # noqa: E402
import analyze as A  # noqa: E402
from angles_cv import row_angles  # noqa: E402

ARM = 'map'
_load0, _sample0 = C.load, C.sample


def load_map(key):
    F = _load0(key)
    M = row_angles(key)
    F['d_map'] = np.nan
    F['map_used'] = False
    F['map_excl'] = False
    for v in 'xy':
        m = (F.view == v).to_numpy()
        j = M.reindex(F.event_id[m].to_numpy())
        tp = np.tan(np.radians(F.d_pass[m].to_numpy()) + np.arctan(F.tan_ref[m].to_numpy()))
        assert np.nanmax(np.abs(j[f'{v}_p1'].to_numpy() - tp)) < 1e-5, key
        F.loc[m, 'd_map'] = np.degrees(np.arctan(j[f'{v}_cv'].to_numpy()) - np.arctan(F.tan_ref[m].to_numpy()))
        F.loc[m, 'map_used'] = j[f'{v}_used'].to_numpy()
        F.loc[m, 'map_excl'] = j[f'{v}_excl'].to_numpy()
    F = F[~F.map_excl]
    if ARM in ('map', 'map40', 'old_same'):
        F = F[F.map_used]
    return F.reset_index(drop=True)


def sample_map(F, p, arm=None, ig=True):
    if ARM == 'old_same':
        return _sample0(F, p, 'd_vt', ig)
    g = _sample0(F, p, 'd_map', ig)
    if ARM != 'map40':
        g['dt'] = g['ds']          # the map replaces the 40 mm tilt cells: only the run's d(tan_ref) line is removed
    return g


def main():
    global ARM
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='map', choices=('map', 'map_all', 'map40', 'old_same'))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    ARM = a.arm
    C.load, C.sample = load_map, sample_map
    out_path = a.out or os.path.join(HERE, 'results', f'floor_budget_{ARM}.json')
    ytoy = json.load(open(A.YTOY))
    out = {}
    for det, key in list(C.CALIB.items()) + [(d, k) for d, k in C.HEADLINE.items()]:
        role = 'calib' if C.CALIB.get(det) == key else 'headline'
        if ARM != 'map_all' and det == 'det4':
            continue                # chamber E has no map: only the map_all arm (= pass 1 there) carries it
        out[f'{det}|{role}'] = r = A.one(det, key, role, ytoy)
        # the exact-model floor (L0: the generation = the fit) next to toy_all; Y: ytoy L0, X: budget_pass1 'floor'
        B = C.budget()['new']
        r['floor_exact'] = {'x': (B.get(f'{det}|{role}|vt|x|ig') or B.get(f'{det}|calib|vt|x|ig') or {}).get('floor'),
                            'y': ytoy.get(det, {}).get('rungs', {}).get('L0', {}).get('all_w')}
        r['arm'] = ARM
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, 'w'), indent=1, default=float)
    print(f'arm {ARM}')
    for k, r in out.items():
        for p, v in r['views'].items():
            st = {L['step']: L for L in v['ladder']}
            fe = r['floor_exact'][p]
            print(f"{k:15s} {p}: n {v['n']:5d} meas {v['measured']:.3f}±{v['measured_err']:.3f} toy_all {v['toy_all']:.3f} "
                  f"U {v['U']:.3f} | clean (topo) s68 {st['topo']['s68']:.3f}±{st['topo']['err']:.3f} n {st['topo']['n']} "
                  f"U_cond {v['U_cond']:.3f} (vs exact floor {fe:.3f}: {C.q(C.q(st['topo']['s68'], fe), 0.05):.3f}) "
                  f"U_core {v['U_core']:.3f} fine {np.sqrt(max(v['fine_cov'], 0)):.3f} xy {r['xy_corr']:+.3f}")


if __name__ == '__main__':
    main()
