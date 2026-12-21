#!/usr/bin/env python3
"""y_budget.py -- the Y remainder of Paper II sec. 5 with a simulation that is a Y view in the generation too.

ladder.py with FD_VIEW=y FD_GENRC=1 (run_queue.sh) spreads the charge of every electron along the resistive strips with the chamber's
own D_RC, and fits it with the production Y model.  This script weights the angles as rerun/paper1_floor/ytoy_collect.py, puts the
result in place of the old Y toy (X-like generation, results/ytoy.json) and reruns the budget of WS2
(rerun/paper1_floor/update_2026-12-21/analyze_map1.py, arm map) on chambers A and B.  Everything else is unchanged.
-> results/ytoy_rc.json, results/y_budget.json (and floor_budget_map_yrc.json, the full budget)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
FL = os.path.join(REPO, 'rerun', 'paper1_floor')
sys.path[:0] = [os.path.join(FL, 'update_2026-12-21'), FL]
import analyze_map1 as M  # noqa: E402
import ytoy_collect as Y  # noqa: E402

IN = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws7', 'ytoy_rc')
OLD = json.load(open(os.path.join(FL, 'results', 'ytoy.json')))
RES = os.path.join(HERE, 'results')


def main():
    toy = json.loads(json.dumps(OLD))
    for det in ('det3', 'det2'):
        w = np.array(OLD[det]['weights'])
        r = dict(weights=w.tolist(), rungs={}, generation='Y: RC spreading in the generation (FD_GENRC=1)')
        for rung in ('L1', 'L8'):
            rows = {a: np.load(glob.glob(os.path.join(IN, f'{det}_{rung}_a{int(a)}_yrc.npy'))[0]) for a in Y.ANG}
            rs = np.random.default_rng(9)
            boot = [Y.wsum({k: v[rs.integers(0, len(v), len(v))] for k, v in rows.items()}, w) for _ in range(100)]
            r['rungs'][rung] = dict(per_angle={str(int(k)): dict(n=len(v), s68=Y.s68(v[:, 1]), bias=float(np.nanmedian(v[:, 1])),
                                                                 chi2dof=float(np.nanmedian(v[:, 2]))) for k, v in rows.items()},
                                    all_w=Y.wsum(rows, w), all_w_err=float(np.std(boot)))
        r['rungs']['L0'] = r['rungs']['L1']                  # analyze_map1 takes the floor from L0: here the production fit on its own model
        r['toy_all'], r['toy_all_err'] = r['rungs']['L8']['all_w'], r['rungs']['L8']['all_w_err']
        toy[det] = r
        print(det, {k: (round(v['all_w'], 3), round(v['all_w_err'], 3), {a: (round(p['s68'], 3), round(p['chi2dof'], 1)) for a, p in v['per_angle'].items()})
                    for k, v in r['rungs'].items() if k != 'L0'})
    p = os.path.join(RES, 'ytoy_rc.json')
    json.dump(toy, open(p, 'w'), indent=1)
    M.A.YTOY = p
    out = os.path.join(RES, 'floor_budget_map_yrc.json')
    sys.argv = ['analyze_map1.py', '--arm', 'map', '--out', out]
    M.main()
    B, S = json.load(open(out)), {}
    for k, v in B.items():
        if k.split('|')[0] in ('det3', 'det2', 'A', 'B') and isinstance(v, dict):
            S[k] = v
    json.dump(S, open(os.path.join(RES, 'y_budget.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
