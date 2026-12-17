"""s09_zs.py -- what zero suppression does to the model-light rate: (1) RAW run71 against its own ZS emulation,
(2) the ZS'd CO2 runs, X view against Y view of the same events, with and without the pre-trigger pedestal subtracted."""
import sys, os, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('PAPER1_ATTACH_DATA', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper1_attach'))
sys.path.insert(0, HERE)
import s02_slope as S
T = S.T
def jk_err(v):
    nb = len(v); return np.sqrt((nb - 1) / nb * ((v - v.mean()) ** 2).sum())
def one(key, v, h, arm, t0, t1, ped=False):
    Z = dict(np.load(os.path.join(S.ST, key + '.npz')))
    y, jk = S.curves(Z, v, arm, h)
    pm = T <= 420
    if ped:
        y = y - y[pm].mean(); jk = jk - jk[:, pm].mean(1)[:, None]
    r = S.rate(y, t0, t1)[0]; rj = np.array([S.rate(q, t0, t1)[0] for q in jk])
    nrm = y[(T >= 1080) & (T <= 1260)].mean()
    return r, jk_err(rj), (y[pm].mean() / nrm if not ped else 0.0)
print('(1) RAW run71: RAW vs emulated 5 sigma / 4 sigma ZS, same events, window [1140, 2520] (700 V) or [1150, 3700]')
for key, w in (('run71_raw__raw700', (1140, 2520)), ('run71_raw__raw450', (1150, 3700)), ('run71_raw__raw275', (1150, 3700))):
    for v, h in (('x', 2), ('y', 8)):
        s = [one(key, v, h, arm, *w) for arm in ('all', 'zs5', 'zs4')]
        print(f'  {key.split("__")[1]} {v}:  RAW {s[0][0]:.3f}+-{s[0][1]:.3f}   zs5 {s[1][0]:.3f} (pedestal {s[1][2]:.3f})   zs4 {s[2][0]:.3f} (pedestal {s[2][2]:.3f})   zs5/RAW {s[1][0] / s[0][0]:.2f}')
print('\n(2) zero-suppressed runs: X (+-2) vs Y (+-8), plateau window chosen inside the column')
rows = [('run63_flat__flat700', 'CF4', (1130, 2600)), ('run55_flatdrift__d700', 'CO2', (1120, 3100)), ('run55_flatdrift__d600', 'CO2', (1120, 3700)),
        ('run55_flatdrift__d500', 'CO2', (1120, 3700)), ('run55_flatdrift__d400', 'CO2', (1120, 3700)), ('run56_m70V__590V', 'CO2', (1120, 3100)),
        ('run56_m70V__625V', 'CO2', (1120, 3100)), ('run59_co2__co2', 'CO2', (1120, 3100))]
for key, gas, w in rows:
    x = one(key, 'x', 2, 'all', *w); y = one(key, 'y', 8, 'all', *w); xp = one(key, 'x', 2, 'all', *w, ped=True); yp = one(key, 'y', 8, 'all', *w, ped=True)
    print(f'  {key:24s} {gas}: X {x[0]:.3f}+-{x[1]:.3f} (ped {x[2]:.2f})   Y {y[0]:.3f}+-{y[1]:.3f} (ped {y[2]:.2f})   X/Y {x[0] / y[0]:.2f}   | pedestal-subtracted: X {xp[0]:.3f}  Y {yp[0]:.3f}  X/Y {xp[0] / yp[0]:.2f}')
