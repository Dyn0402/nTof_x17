"""pad_class.py -- a third, independent observable for the registration phase: the contrast between the two pad classes.

X and Y pads alternate like a checkerboard. A resistive strip centred on a pad column (phi = 0) feeds X and Y pads in ALTERNATING rows; a
strip over the border of two columns (phi = pi) feeds both in EVERY row. The charge runs along the strip, so the Y share s1y of an
event whose peak is over a Y pad differs from one over an X pad by a contrast K(phi) = K0 + K1 cos(phi), with K1 of the sign of K0
(the contrast is largest for centred strips) and no sin term. The phase plane comes from one_phase.py (X view only, joint fit).
s1y = sessions + sinks: [1, cos, sin] + class * [K0, K1 cos, K2 sin], class = +-1 = parity of (column + row).
X-view labels move with the asymmetry (the October 'migration'), which changes the contrast as well: the null boards and random phase
planes tell how much structure the contrast has by itself.
"""
import json
import numpy as np
import survey as S, one_phase as O
rng = np.random.default_rng(4)
J1 = json.load(open('results/one_phase.json')); out = {}


def run(b, p, nn=2000):
    d = S.table(b); d = d[(d.s1y.abs() < 3) & (d.s1.abs() < 3)]
    U, W = (d.c.values - 255.5) * .0078, (d.r.values - 255.5) * .0078
    k = np.where((d.c + d.r) % 2 == 0, 1., -1.); y = d.s1y.values
    y = np.clip(y, *np.percentile(y, [1, 99])); y = y - d.assign(y=y).groupby('sess').y.transform('mean').values
    if np.cov(k, y)[0, 1] < 0: k = -k                                   # class +1 = the one with the larger Y share (X pads)

    def f(q, i=slice(None)):
        h = O.ph(q, U[i], W[i]); c, s = np.cos(h), np.sin(h)
        return np.linalg.lstsq(np.c_[np.ones(len(c)), c, s, k[i], k[i] * c, k[i] * s, k[i] * U[i], k[i] * W[i]][:, :6], y[i], rcond=None)[0][3:]
    v = f(p); e = np.std([f(p, rng.integers(0, len(y), len(y))) for _ in range(200)], 0)
    g = np.hypot(*p[1:]); n = []
    for _ in range(nn):
        th, kk = rng.uniform(0, 2 * np.pi), rng.uniform(.5, 1.5) * g
        n.append(f([rng.uniform(0, 2 * np.pi), kk * np.cos(th), kk * np.sin(th)])[1])
    return dict(n=len(y), K0=[v[0], e[0]], K_cos=[v[1], e[1]], K_sin=[v[2], e[2]], p_null=float(np.mean(np.array(n) >= v[1])), null_rms=float(np.std(n)))


for b in ('det3 June-15', 'det2', 'det4', 'det3 May', 'det1'):
    for q in ([S.NAME[b]] if S.NAME[b] in J1 else ['A', 'B']):
        o = run(b, np.array(J1[q]['joint']['phase'])); out[f'{S.NAME[b]}|{q}'] = o
        print(f"{S.NAME[b]:5s} plane {q}: K0 {o['K0'][0]:+.3f}+-{o['K0'][1]:.3f}  cos {o['K_cos'][0]:+.3f}+-{o['K_cos'][1]:.3f}  sin {o['K_sin'][0]:+.3f}+-{o['K_sin'][1]:.3f}  p(null) {o['p_null']:.3f}  (null rms {o['null_rms']:.3f})")
json.dump(out, open('results/pad_class.json', 'w'), indent=1, default=float)
