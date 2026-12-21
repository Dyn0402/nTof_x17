#!/usr/bin/env python3
"""pillar_toy.py DET N [JOBS] [S0] -- the pillar term of the §5 budget in the floor simulation, event-paired.

Generation and fit: detector_rnd/pillars/toy.py event() (floor_toy.py physics in x AND y, electrons landing within R of a
pillar removed, the X view fitted with the exact mean model, started at the truth).  Changes against toy.py:
  * the triangular lattice at the measured spacing 4.49 mm (hex_<CH>.json: 4.49-4.50 mm) instead of 4.5;
  * sigma0 = S0 (default 0.30 mm, the production value) in the generation AND the fit (exact model);
  * the track directions (tan_x, tan_y) are drawn from the chamber's own bench ig sample (floor frames, both views of the
    same event), so the angle mix is the bench's;
  * every event is read out for R = 0 (no pillars) and the effective radii 0.50, 0.625, 0.717, 0.75 mm
    (diameter 1.0, 1.25 = A, 1.43 = B, 1.5 mm): the bracket 1.0-1.5 mm of the pillar study plus each chamber's value.
Output: $WORK_DATA/paper2_update/ws2/toy/pillar_<DET>_s<S0>.npy, rows (tx, ty, [dtan_deg, lost] per config).
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(REPO, 'detector_rnd', 'pillars')]
import toy as Y  # noqa: E402
from toy import F  # noqa: E402

OUT = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws2', 'toy')
FRAMES = os.environ.get('FLOOR_FRAMES', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws2',
                                                     'frames'))
A_LAT = 4.49
RADII = (0.0, 0.50, 0.625, 0.717, 0.75)
ROWS = {'det3': ('sat_det3', 'c26__mx17_det3_p2_det1_overnight_6-27-26__long_run_p2_det1_sanity_check__mx17_3'),
        'det2': ('o22_long_det2', 'c26__mx17_det2_det3_overnight_6-22-26__long_run__mx17_2')}


def directions(det):
    T = []
    for k in ROWS[det]:
        f = pd.read_parquet(os.path.join(FRAMES, f'{k}.parquet'), columns=['event_id', 'view', 'tan_ref', 'ig'])
        f = f[f.ig]
        j = f[f.view == 'x'][['event_id', 'tan_ref']].merge(f[f.view == 'y'][['event_id', 'tan_ref']], on='event_id')
        T.append(j[['tan_ref_x', 'tan_ref_y']].to_numpy())
    T = np.concatenate(T)
    return T[(np.abs(T) < 0.36).all(1)]


def job(a):
    det, n, seed, s0, dirs = a
    P = F.params(det, 'full')
    P['s0'] = s0
    tmpl = F.load_template(det)
    adc = F.adc_scale(F.params(det, 'full'), np.random.default_rng(12345))
    rng = np.random.default_rng(seed)
    cfgs = [(r, A_LAT) for r in RADII]
    out = []
    for _ in range(n):
        tx, ty = dirs[rng.integers(len(dirs))]
        th, ph = np.arctan(np.hypot(tx, ty)), np.arctan2(ty, tx)
        e = Y.event(th, ph, P, adc, tmpl, rng, cfgs)
        out.append([tx, ty] + [v for c in e for v in (c[1], c[0])])
    return out


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    det, n = sys.argv[1], int(sys.argv[2])
    nj = int(sys.argv[3]) if len(sys.argv) > 3 else 14
    s0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.30
    dirs = directions(det)
    chunk = 50
    js = [(det, chunk, 7000 + i, s0, dirs) for i in range(n // chunk)]
    with ProcessPoolExecutor(nj) as ex:
        o = np.array(sum(ex.map(job, js), []), float)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f'pillar_{det}_s{s0:.2f}.npy')
    np.save(p, o)
    print(p, o.shape)
