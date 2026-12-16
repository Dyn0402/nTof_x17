"""shape.py -- is the steep crossing of chamber B's asymmetry at phase 180 deg (gap over the pad centre) what the static model gives?
Steepness = slope of a1 at 180 deg over the slope at 0 deg (sine: 1), from a1 = a0 + B1 sin f + B2 sin 2f; ratio = (B1 - 2 B2)/(B1 + 2 B2)."""
import json
import numpy as np
import model as Mo, one_phase as O
out = {}
R = json.load(open('results/one_phase.json')); rng = np.random.default_rng(3)
for n, b in (('A', 'det3 June-15'), ('B', 'det2'), ('E', 'det4')):
    U, W, s, a, J, _ = O.prep(b); f = O.ph(R[n]['blind']['phase'], U, W); X = np.c_[np.ones(len(f)), np.sin(f), np.sin(2 * f)]
    c = [np.linalg.lstsq(X[i], a[i], rcond=None)[0] for i in [np.arange(len(f))] + [rng.integers(0, len(f), len(f)) for _ in range(300)]]
    e = np.std(c[1:], 0); out[n] = dict(B1=[c[0][1], e[1]], B2=[c[0][2], e[2]]); print(f'{n}: B1 {c[0][1]:+.3f}+-{e[1]:.3f}  B2 {c[0][2]:+.3f}+-{e[2]:.3f}')
print('static model, 486 on 780: B2/B1 (positive ratio < 0 = steeper at 180 deg)')
u = (np.arange(16) + .5) / 16 * 780; f = 2 * np.pi * u / 780
for blur in (60., 200.):
    for g in (.5, 1.):
        for sig in (250., 350.):
            a = np.array([Mo.resp(sig, 486, 780, x, g, blur)[1] for x in u]); B1, B2 = (2 * np.mean(a * np.sin(k * f)) for k in (1, 2))
            out[f'model blur {blur:.0f} g {g} sig {sig:.0f}'] = [B1, B2]; print(f'  blur {blur:3.0f} g {g} sig {sig:.0f}: B1 {B1:+.3f} B2 {B2:+.3f}', flush=True)
json.dump(out, open('results/shape.json', 'w'), indent=1, default=float)
