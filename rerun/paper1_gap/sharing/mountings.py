#!/usr/bin/env python3
"""mountings.py -- the second open item of Paper I Sec. 5.1: what changes the drift-time map of a chamber between mountings?

The drift-time map of every mounting (delta ln q_u90 as a P-spline in the strip frame, the audit's R3 / Q15 recipe with the
dependence on the track angle removed) is compared with the map of the same chamber at n_TOF (the audit's R2 fields:
beam-off muons and late beam tracks).  The audit compared bench mountings with each other only.
Evaluated on the disc |(U, W)| <= 1.35 (135 mm).  "fine" = the map minus its quadratic.
-> results/mountings.json, $SHARING_WORK/mountings.npz (the maps, for the figure)
"""
import json
import os
import pickle
import warnings

import numpy as np

import lib as L
import r3_lib as R3
import r2_lib as R2
import q15_windows as Q15   # prints the audit's pair table on import

warnings.filterwarnings('ignore')
RAD = 1.35
g = np.linspace(-RAD, RAD, 41)
GU, GW = [a.ravel() for a in np.meshgrid(g, g, indexing='ij')]
IN = GU ** 2 + GW ** 2 <= RAD ** 2
PU, PW = GU[IN], GW[IN]
Q = L.P(PU, PW)
rng = np.random.default_rng(3)


def bench_map(name, idx=None):
    D, info, _ = R3.load_mounting(name)
    ok = np.isfinite(D.lnq)
    if name == 'C':
        ok &= (D.row == 0)        # the last row only: the first two are censored by the depth grid (audit, follow-up q)
    y = Q15.angle_free(D, ok)
    sel = np.flatnonzero(ok)
    if idx is not None:
        sel = sel[idx(len(sel))]
    spl = R3.R1.Spl(8)
    c, _ = spl.fit(D.U[sel], D.W[sel], y[sel] - np.mean(y[sel]), 0.1)
    return spl.basis(PU, PW) @ c, info


maps, meta = {}, {}
for name in ('A625', 'A628', 'B', 'C', 'D', 'E623', 'E624'):
    m, info = bench_map(name)
    h1, _ = bench_map(name, lambda n: rng.permutation(n)[:n // 2])
    h2, _ = bench_map(name, lambda n: rng.permutation(n)[:n // 2])
    maps['bench ' + name] = m
    meta['bench ' + name] = dict(drift_V=info[0]['volt'][1], slot='top' if info[0]['z_x'] > 500 else 'bottom', half_a=h1, half_b=h2)
F = pickle.load(open(f'{R2.OUT}/fields.pkl', 'rb'))
for ch in 'ABCD':
    for arm in ('cosmic', 'late'):
        f = F[(ch, arm, 'all')]
        spl = R2.Spl(int(round(np.sqrt(len(f['c'])))))
        maps[f'nTOF {ch} {arm}'] = spl.basis(PU, PW) @ f['c']


def quad(m):
    return np.linalg.lstsq(Q, m, rcond=None)[0]


def fine(m):
    return m - Q @ quad(m)


def cc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float(a @ b / np.sqrt(a @ a * b @ b))


R = dict(coef={}, pairs={}, split_half={})
for n, m in maps.items():
    c = quad(m)
    R['coef'][n] = dict(zip(L.NAMES, [float(v) for v in c[1:]]), rms=float(m.std()), rms_fine=float(fine(m).std()), **{k: v for k, v in meta.get(n, {}).items() if k in ('drift_V', 'slot')})
    if n in meta:
        a, b = meta[n]['half_a'], meta[n]['half_b']
        R['split_half'][n] = dict(full=cc(a, b), fine=cc(fine(a), fine(b)))   # the halves overlap by chance: an upper estimate of the ceiling
names = list(maps)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        R['pairs'][f'{a} | {b}'] = dict(full=cc(maps[a], maps[b]), fine=cc(fine(maps[a]), fine(maps[b])))
os.makedirs(L.RES, exist_ok=True)
json.dump(R, open(f'{L.RES}/mountings.json', 'w'), indent=1)
np.savez(f'{L.WORK}/mountings.npz', PU=PU, PW=PW, **{n.replace(' ', '_'): m for n, m in maps.items()})
SAME = [('bench A628', 'nTOF A cosmic'), ('bench A625', 'nTOF A cosmic'), ('bench A625', 'bench A628'), ('bench B', 'nTOF B cosmic'),
        ('bench C', 'nTOF C cosmic'), ('bench D', 'nTOF D cosmic'), ('bench E623', 'bench E624'), ('nTOF A cosmic', 'nTOF A late'), ('nTOF C cosmic', 'nTOF C late')]
print('\nsame chamber, two mountings: correlation of the full map / of the fine part')
for a, b in SAME:
    p = R['pairs'][f'{a} | {b}']
    print(f'  {a:14s} | {b:14s}  {p["full"]:+.2f} / {p["fine"]:+.2f}')
print('\nquadratic coefficients of delta ln T (% per (100 mm)^k)')
for n in names:
    c = R['coef'][n]
    print(f'  {n:16s} ' + '  '.join(f'{k} {100 * c[k]:+6.2f}' for k in L.NAMES) + f'   rms {100 * c["rms"]:.2f} / fine {100 * c["rms_fine"]:.2f}')
