#!/usr/bin/env python3
"""wall_joint.py -- W/z from A-C lines and capsule tracks on the same SiPM-wall boundaries, boundary positions free.

u = strip position in the structure frame, u2 = the other chamber's position mirrored into the same direction.  A straight
line reaches the wall at  x_w = u + r (u - u2),  r = (W - z) / (2 z).  A track from the beam axis is the line with
u2 = -u, so x_w = u (1 + 2 r).  The wall boundary k sits at the unknown U_k.  Capsule tracks fix the strip position u_k
of each boundary very precisely; therefore U_k = u_k (1 + 2 r) + a with no use of the surveyed bar positions, and the A-C lines at
other slopes measure r.  z = W / (1 + 2 r) still needs the surveyed wall depth W (scintillator assumed at the middle
of a 35 mm deep container), so +-5 mm on W is +-3.5 mm on z.

    wall_joint.py --capsule wall_tracks.parquet
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import wall_lever as WL  # noqa: E402
W = 332.0


def probs(x, U, s, e):
    c = np.c_[np.zeros(len(x)), ndtr((U[None] - x[:, None]) / s), np.ones(len(x))]
    return (c[:, 1:] - c[:, :-1]) * (1 - e) + e / 4


def nll_caps(p, u, g, n):
    uk, s, e = np.sort(p[:3]), np.exp(p[3]), 1 / (1 + np.exp(-p[4]))
    return -np.sum(n * np.log(np.clip(probs(u, uk, s, e)[np.arange(len(u)), g], 1e-12, None)))


def nll_line(p, u, j, g, uk):
    r, a, s, e = p[0], p[1], np.exp(p[2]), 1 / (1 + np.exp(-np.clip(p[3], -30, 30)))
    return -np.sum(np.log(np.clip(probs(u + r * j, uk * (1 + 2 * r) + a, s, e)[np.arange(len(u)), g], 1e-12, None)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--capsule', required=True); ap.add_argument('--events', default='/media/ucla/work/nTof_x17/ac_tof/ac_tof_events.parquet')
    ap.add_argument('--out', default=str(HERE / 'results' / 'wall_joint.json')); a = ap.parse_args()
    C = pd.read_parquet(a.capsule); C = C[C.ng == 1]
    d = pd.read_parquet(a.events); tot, dif = d.wA_x + d.wC_x, (d.wA_x - d.wC_x) / (1 + 2 * WL.R0)
    d['xA'], d['xC'] = (tot + dif) / 2, (tot - dif) / 2
    rng, out = np.random.default_rng(1), []
    for arm, oth, sg in (('A', 'C', 1.), ('C', 'A', -1.)):
        q = C[C.arm == arm]; t = np.sign(np.corrcoef(q.x_local, q.tanx)[0, 1])
        mt = q.x_local - t * q.tanx * 234.6; q = q[(mt - mt.median()).abs() < 8]
        # the two tables' frames: local x of the stack (structure frame u_mm) against the lines' global x
        h = q.groupby([np.round(q.u_mm), 'g']).size().reset_index(name='n')
        pc = minimize(nll_caps, [-95, -20, 55, 2.5, -4], args=(h.u_mm.to_numpy(float), h.g.to_numpy(int), h.n.to_numpy(float)), method='Nelder-Mead', options=dict(maxiter=8000, xatol=1e-3, fatol=1e-2)).x
        uk = np.sort(pc[:3])
        for nm, m in (('sep<20 |j-2u|>40', (d.sep < 20)), ('sep<60', d.sep < 60), ('sep<20 wall+plastic both arms', (d.sep < 20) & (d.wngrp_A == 1) & (d.wngrp_C == 1) & (d.pb_A >= 0) & (d.pb_C >= 0))):
            e = d[m & (d[f'wngrp_{arm}'] == 1) & (d.jdca > 40)]
            u = sg * e[f'x{arm}'].to_numpy(float); j = u - sg * e[f'x{oth}'].to_numpy(float); g = e[f'wg_{arm}'].to_numpy(int)
            f = lambda i: min((minimize(nll_line, [r0, 0., 2.7, -3.], args=(u[i], j[i], g[i], uk), method='Nelder-Mead', options=dict(maxiter=4000)) for r0 in (.15, .25)), key=lambda o: o.fun).x
            p = f(np.arange(len(u))); b = np.std([f(rng.integers(0, len(u), len(u)))[0] for _ in range(25)])
            z = W / (1 + 2 * p[0]); out.append(dict(arm=arm, sel=nm, n=len(u), caps_boundaries=uk.round(2).tolist(), r=p[0], r_err=b, z=z, z_err=2 * b * z / (1 + 2 * p[0]), offset=p[1], sigma=float(np.exp(p[2])), U=(uk * (1 + 2 * p[0])).round(1).tolist()))
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[-1].items()}, flush=True)
    json.dump(dict(W=W, rows=out), open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
