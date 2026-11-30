#!/usr/bin/env python3
"""refit_setup.py -- prepare the controlled re-fit: 1,600 selected tracks of chamber A Run 1 and seven copies of the pass-1
bundle that differ in one sharing parameter of the forward model.

  base    the pass-1 bundle (must reproduce the pass-1 table exactly)
  sx_hi   sigma_p0_x 0.300 -> 0.345 mm (prompt footprint of the X view, +15 %)      sx_lo   0.255 mm (-15 %)
  dy_hi   rc_D_y x 1.3 (spreading along the resistive strips, Y view)               dy_lo   x 0.7
  as_p    rc_asym_x = +0.13, tau 110 ns (a delayed copy on the lower-position neighbour: the measured X neighbour
          asymmetry, off in pass 1)                                                 as_m    the same on the other side

Needs the staged Run 1 inputs of rerun/m3_pointing (stage_reco.py: $WORK_DATA/nTof_x17/m3_pointing/{bench,reco/calib_bundle}).
Then run refit_run.sh, then analyze.py.
"""
import json
import os
import shutil

import numpy as np
import pandas as pd

from lib import DL, WORK

M3P = os.path.join(os.environ.get('WORK_DATA', os.path.expanduser('~/x17_local')), 'nTof_x17', 'm3_pointing')
SRC = f'{M3P}/reco/calib_bundle'
OUT = f'{WORK}/refit'
os.makedirs(OUT, exist_ok=True)
d = DL.load('det3:sat')
pick = np.sort(np.random.default_rng(11).choice(d.event_id.values, 1600, replace=False))
pd.DataFrame(dict(event_id=pick)).to_csv(f'{OUT}/events.csv', index=False)
b0 = json.load(open(f'{SRC}/bundle.json'))
V = {'base': {}, 'sx_hi': {'sigma_p0_x': 0.345}, 'sx_lo': {'sigma_p0_x': 0.255},
     'dy_hi': {'rc_D_y': b0['hyper']['rc_D_y'] * 1.3}, 'dy_lo': {'rc_D_y': b0['hyper']['rc_D_y'] * 0.7},
     'as_p': {'rc_asym_x': 0.13, 'rc_asym_tau_x': 110.0}, 'as_m': {'rc_asym_x': -0.13, 'rc_asym_tau_x': 110.0}}
for k, h in V.items():
    os.makedirs(f'{OUT}/{k}/calib_bundle', exist_ok=True)
    for n in ('arrays.npz', 'w0kw.json'):
        shutil.copy(f'{SRC}/{n}', f'{OUT}/{k}/calib_bundle/{n}')
    b = json.loads(json.dumps(b0))
    b['hyper'].update(h)
    json.dump(b, open(f'{OUT}/{k}/calib_bundle/bundle.json', 'w'), indent=1)
    print(k, h)
