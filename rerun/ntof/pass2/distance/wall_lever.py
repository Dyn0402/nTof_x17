#!/usr/bin/env python3
"""wall_lever.py -- where the strip planes of A and C are, from cosmic muons, the SiPM walls and the plastics only.

No drift gap, no drift velocity and no reconstructed angle enters.  A muon through A and C gives two positions, x_A and
x_C, on the two strip planes.  The straight line through them meets the wall behind chamber A at

    x_wall = x_A + r (x_A - x_C),      r = (distance strips -> wall) / (distance strips A -> strips C).

The fired wall group changes at known bar boundaries (100 mm apart), so the x_A at which it changes depends on the
slope, and that dependence measures r.  The surveys place the wall scintillator 127.5 mm and the plastics ~218 mm
behind the mylar window, and the windows 204.5 mm from the beam axis.  With the strip plane z from the axis,
r_wall = (332.0 - z) / 2z: 0.2076 for z = 234.6 (window on the cathode), 0.1928 for z = 239.6 (5 mm of gas between
them).  The plane measured is the one the reconstruction's p0 refers to, which is the plane the angle truth needs.

Likelihood per event: the fired group (exactly one) given x_wall, boundaries smeared by a Gaussian sigma, a flat
accidental fraction eps; free per (arm, layer): r, offset o, sigma, eps.  Events: ac_tof.py's table (beam runs, 10-80 ms,
one gated track in A and in C), lines within SEP mm, more than JDCA mm from the beam axis (no capsule pairs).

    wall_lever.py [--events PARQUET] [--sep 20] [--jdca 60] [--boot 100] [--out results/wall_lever.json]
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
WD = os.environ.get('WORK_DATA', '/media/ucla/work')
R0 = 97.4 / 469.2                             # the r ac_tof.py used to make its wall columns: undone here
W_WALL = {'A': 204.5 + 127.5, 'C': 204.5 + 127.5}
W_PLAS = {'A': 204.5 + 218.2, 'C': 204.5 + 216.2}
WALL_B = np.array([-125.0, -25.0, 75.0])      # group boundaries, structure frame u
PINW = {'A': 16.35, 'C': 17.3}                # plastics are centred on the chamber: L/R boundary at u = -pinwheel


def nll(p, u, j, g, B):
    r, o, ls, le = p
    s, e = np.exp(ls), 1 / (1 + np.exp(-le))
    x = u + r * j + o
    c = np.c_[np.ones(len(x)), ndtr((x[:, None] - B[None, :]) / s), np.zeros(len(x))]     # P(group >= k)
    P = c[np.arange(len(x)), g] - c[np.arange(len(x)), g + 1]
    return -np.log((1 - e) * P + e / (len(B) + 1) + 1e-300).sum()


def fit(u, j, g, B, r0):
    best = None
    for s0 in (3.0, 10.0):
        m = minimize(nll, [r0, 0.0, np.log(s0), -3.0], args=(u, j, g, B), method='Nelder-Mead',
                     options=dict(xatol=1e-5, fatol=1e-3, maxiter=4000, initial_simplex=None))
        best = m if best is None or m.fun < best.fun else best
    return best.x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--events', default=f'{WD}/nTof_x17/ac_tof/ac_tof_events.parquet')
    ap.add_argument('--sep', type=float, default=20.0); ap.add_argument('--jdca', type=float, default=60.0)
    ap.add_argument('--boot', type=int, default=60)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'wall_lever.json'))
    a = ap.parse_args()
    d = pd.read_parquet(a.events)
    tot, dif = d.wA_x + d.wC_x, (d.wA_x - d.wC_x) / (1 + 2 * R0)
    d['xA'], d['xC'] = (tot + dif) / 2, (tot - dif) / 2
    d = d[(d.sep < a.sep) & (d.jdca > a.jdca)]
    rng = np.random.default_rng(1)
    out = dict(n=len(d), sep=a.sep, jdca=a.jdca, fits={})
    for arm, oth, sg in (('A', 'C', 1.0), ('C', 'A', -1.0)):
        for layer in ('wall', 'plastic'):
            if layer == 'wall':
                q = d[(d[f'wngrp_{arm}'] == 1)]; g = q[f'wg_{arm}'].to_numpy(int); B, W = WALL_B, W_WALL[arm]
            else:
                q = d[d[f'pb_{arm}'] >= 0]; g = q[f'pb_{arm}'].to_numpy(int); B, W = np.array([-PINW[arm]]), W_PLAS[arm]
            u, uo = sg * q[f'x{arm}'].to_numpy(float), sg * q[f'x{oth}'].to_numpy(float)
            j = u - uo
            best, lab = None, None
            rp = {z: (W - z) / (2 * z) for z in (234.6, 239.6)}
            # group number may run along +u or -u: take the orientation with the better likelihood
            for flip in (False, True):
                gg = (len(B) - g) if flip else g
                p = fit(u, j, gg, B, np.mean(list(rp.values())))
                f = nll(p, u, j, gg, B)
                if best is None or f < best:
                    best, P, lab, G = f, p, flip, gg
            bs = []
            for _ in range(a.boot):
                i = rng.integers(0, len(u), len(u))
                m = minimize(nll, P, args=(u[i], j[i], G[i], B), method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-2))
                bs.append(m.x)
            e = np.std(bs, axis=0)
            r, er = P[0], e[0]
            out['fits'][f'{arm}_{layer}'] = dict(
                n=len(u), r=float(r), r_err=float(er), offset_mm=float(P[1]), offset_err=float(e[1]),
                sigma_mm=float(np.exp(P[2])), eps=float(1 / (1 + np.exp(-P[3]))), flipped=bool(lab),
                r_pred={str(k): float(v) for k, v in rp.items()}, z_mm=float(W / (1 + 2 * r)),
                z_err=float(2 * W * er / (1 + 2 * r) ** 2))
            f = out['fits'][f'{arm}_{layer}']
            print(f"{arm} {layer:8s} n {f['n']:5d}  r {r:.4f} +- {er:.4f} (234.6: {rp[234.6]:.4f}, 239.6: {rp[239.6]:.4f})"
                  f"  z {f['z_mm']:.1f} +- {f['z_err']:.1f} mm  offset {P[1]:+.1f} +- {e[1]:.1f}  sigma {f['sigma_mm']:.1f} eps {f['eps']:.3f}"
                  f" flip {lab}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
