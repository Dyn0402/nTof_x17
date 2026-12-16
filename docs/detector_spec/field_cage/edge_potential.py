"""edge_potential.py -- does the field cage explain the X angle bias near the unpassivated sides, and which resistor does chamber E lack?

2-D potential of the drift volume next to one side wall (x from the wall, z from the mesh): mesh at 0, cathode at 1 (z = 30 mm), three copper rings at
5-10, 15-20, 25-30 mm on 1.6 mm of FR4 (eps 4.4), the aluminium frame (grounded) behind it. The bare FR4 has no known potential, so it is solved in two limits:
  'clean'   no charge on the FR4 (the dielectric and the frame behind it set its potential);
  'charged' the FR4 has collected charge until no field line ends on it (zero normal field), the steady state of an insulator in a drifting gas.
Electrons follow the field lines from a vertical track (no diffusion). The bias is the slope of landing position against drift time x v0,
as the fit reads it; + = charge pushed inwards. Strip 0 is 4.1 mm from the wall (406.8 mm between the walls, 398.6 mm of strips).
Data: rework_2026-12-16/edge_bias_by_chain.txt (medians, mean of the two x sides; B separately).
Usage: .venv/bin/python docs/detector_spec/field_cage/edge_potential.py -> out/edge_potential.json, .txt
"""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.ndimage import map_coordinates
H, G, LX, FR, OFF = .2, 30., 90., 1.6, 4.1
NW, NX, NZ = int(FR / H), int(LX / H), int(G / H)
OUT = Path(__file__).resolve().parent / 'out'


def solve(V, bare):
    """V: ring potentials bottom to top, None = floating without net charge. Returns phi(x, z) of the gas."""
    n = NW + NX; x = (np.arange(n) - NW + .5) * H; z = (np.arange(NZ) + .5) * H
    eps = np.where(x < 0, 4.4, 1.)[:, None] * np.ones(NZ)
    lab = -np.ones((n, NZ), int)
    for k, (a, b) in enumerate(((5, 10), (15, 20), (25, 30))): lab[NW - 1, (z > a) & (z < b)] = k
    idx = np.arange(n * NZ).reshape(n, NZ)
    ex = 2 * eps[1:] * eps[:-1] / (eps[1:] + eps[:-1]); ez = np.where(True, eps[:, 1:], 0)
    if bare == 'charged': ex[NW - 1, lab[NW - 1] < 0] = 0.                                # no flux from the gas into the bare FR4
    I = np.r_[idx[:-1].ravel(), idx[:, :-1].ravel()]; J = np.r_[idx[1:].ravel(), idx[:, 1:].ravel()]; w = np.r_[ex.ravel(), ez.ravel()]
    A = coo_matrix((np.r_[w, w], (np.r_[I, J], np.r_[J, I])), shape=(n * NZ,) * 2).tocsr(); D = np.asarray(A.sum(1)).ravel(); b = np.zeros(n * NZ)
    D[idx[:, 0]] += 2 * eps[:, 0]; D[idx[:, -1]] += 2 * eps[:, -1]; b[idx[:, -1]] += 2 * eps[:, -1]      # mesh 0, cathode 1
    D[idx[0]] += 2 * eps[0]                                                              # grounded frame
    q = lab.ravel(); fr = q < 0; M = (coo_matrix((D, (np.arange(n * NZ),) * 2)) - A).tocsr(); L = splu(M[fr][:, fr].tocsc())
    def full(v):
        p = np.zeros(n * NZ); 
        for k in range(3): p[q == k] = v[k]
        return p
    def sol(v, src):
        p = full(v); p[fr] = L.solve(b[fr] * src - M[fr][:, ~fr] @ p[~fr]); return p
    base = sol([0, 0, 0], 1.); U = [sol(e, 0.) for e in np.eye(3)]
    Q = lambda p, s: np.array([(M @ p - b * s)[q == k].sum() for k in range(3)])
    q0, C = Q(base, 1.), np.array([Q(u, 0.) for u in U]).T
    fl = [k for k in range(3) if V[k] is None]; v = np.array([0. if t is None else t for t in V], float)
    if fl: v[fl] = np.linalg.solve(C[np.ix_(fl, fl)], -(q0 + C @ v)[fl])
    return (base + sum(a * u for a, u in zip(v, U))).reshape(n, NZ)[NW:], v


def bias(phi, d, nz=58):
    """slope of the landing position against drift time for a vertical track at strip coordinate d"""
    gx, gz = np.gradient(phi, H); z0 = np.linspace(.5, 29.5, nz); x = np.full(nz, d + OFF); z = z0.copy(); t = np.zeros(nz); E0 = 1 / G; dt = .05
    live = np.ones(nz, bool); lost = np.zeros(nz, bool)
    f = lambda g, a, c: map_coordinates(g, [a / H - .5, c / H - .5], order=1, mode='nearest')
    for _ in range(4000):
        ex, ez = f(gx, x, z), f(gz, x, z); e = np.hypot(ex, ez) + 1e-12
        k = live; s = dt * np.sqrt(e / E0)                                               # weak field dependence of v
        x = np.where(k, x - ex / e * s, x); z = np.where(k, z - ez / e * s, z); t = np.where(k, t + dt, t)
        lost |= live & (x < .1); live &= (z > .1) & (x > .1)
        if not live.any(): break
    ok = ~lost & ~live
    if ok.sum() < 20: return np.nan, ok.mean()
    return np.polyfit(t[ok], x[ok], 1)[0], ok.mean()


if __name__ == '__main__':
    CASES = {'3 resistors (A, C, D)': (1 / 3, 2 / 3, 1.), 'E: ring 1 wired to ground': (0., .5, 1.), 'E: rings 1 and 2 joined': (.5, .5, 1.), 'E: rings 2 and 3 joined': (.5, 1., 1.),
             'B: rings 1, 2 float, pogo on': (None, None, 1.), 'B: all rings float': (None, None, None), 'ideal wall (no cage needed)': None}
    BD = ((5, 10), (10, 15), (15, 20), (20, 30)); out = {}; lines = [f"{'case':32s} {'bare FR4':8s} rings            " + ' '.join(f'{a}-{b} mm'.rjust(9) for a, b in BD)]
    for k, V in CASES.items():
        if V is None: continue
        for bare in ('clean', 'charged'):
            phi, v = solve(V, bare); r = [np.nanmean([bias(phi, d)[0] for d in np.linspace(a + .5, b - .5, 5)]) for a, b in BD]
            out[f'{k}|{bare}'] = dict(rings=v.tolist(), bias=[float(q) for q in r]); lines.append(f"{k:32s} {bare:8s} " + '/'.join(f'{q:.2f}' for q in v) + '   ' + ' '.join(f'{q:+9.3f}' for q in r))
    lines += ['', 'data, mean of the two x sides   A                          +0.126    +0.101    +0.049    +0.025', '                                C                          +0.109    +0.041    +0.018    -0.006',
              '                                E                          -0.032    -0.008    -0.048    +0.002', '                                B, low x / high x          -0.17/+0.31 -0.22/+0.23 -0.16/+0.16 -0.08/+0.07']
    print('\n'.join(lines)); (OUT / 'edge_potential.txt').write_text('\n'.join(lines) + '\n'); json.dump(out, open(OUT / 'edge_potential.json', 'w'), indent=1)
