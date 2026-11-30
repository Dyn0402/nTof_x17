#!/usr/bin/env python3
"""model_shape.py -- what the forward model itself predicts for the shape observables of a vertical track (f1, f2, f3 of
lib.shapes; the fourth number is a_Q), as a function of its sharing parameters.  This translates a change of a model parameter into the units in which
the data are measured.  -> results/model_shape.json"""
import json
import os

import numpy as np

from lib import RES, WORK, REPO  # noqa: F401
from wft.calib import CalibrationBundle
import wft.model as wm

cal = CalibrationBundle.load(f'{WORK}/refit/base/calib_bundle')
wm.use_calibration(cal)
wm.set_nsamp(32)
H0 = dict(wm.HYPER)
pos = (np.arange(17) - 8) * 0.78
q = np.zeros(wm.K)
q[:int(round(760 / wm.DT))] = 1.0        # a uniform column of 760 ns (the golden runs)


def obs(plane, hyper, nsub=13):
    out = []
    for u in (np.arange(nsub) + 0.5) / nsub * 0.78 - 0.39:
        Wv = wm.model_waveforms(plane, pos, u, 0.0, 300.0, q, hyper)
        Q = Wv[:, 3:30].sum(1)
        i = int(np.argmax(Q))
        qq = Q[i - 3:i + 4]
        out.append([(qq[2] + qq[4]) / qq[3], (qq[1] + qq[5]) / qq[3], (qq[0] + qq[6]) / qq[3], (qq[2] - qq[4]) / (qq[2] + qq[4])])
    return [float(v) for v in np.mean(out, axis=0)]


R = {'hyper': H0, 'x': {}, 'y': {}, 'asym': {}}
for v in (0.21, 0.255, 0.30, 0.345, 0.39):
    R['x'][f'{v:.3f}'] = obs('x', dict(H0, sigma_p0_x=v))
for f in (0.5, 0.7, 1.0, 1.3, 1.6):
    R['y'][f'{f:.1f}'] = obs('y', dict(H0, rc_D_y=H0['rc_D_y'] * f))
for a in (-0.13, 0.0, 0.13):
    R['asym'][f'{a:+.2f}'] = obs('x', dict(H0, rc_asym_x=a, rc_asym_tau_x=110.0))
os.makedirs(RES, exist_ok=True)
json.dump(R, open(f'{RES}/model_shape.json', 'w'), indent=1)
for k in ('x', 'y', 'asym'):
    for a, b in R[k].items():
        print(k, a, ['%.3f' % v for v in b])
