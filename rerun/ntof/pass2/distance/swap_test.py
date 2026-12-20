#!/usr/bin/env python3
"""swap_test.py -- does each n_TOF arm carry the drift window of its own bench chamber?

Inputs: the drift-time (gap) maps of rerun/paper1_gap/audit/b1_maps.npz: five bench chambers and the four n_TOF arms on one grid of the
strip frame (PU, PW).  For every (n_TOF arm, bench chamber) pair and each of the 8 orientations of the bench map (4
rotations, with and without a mirror; a drift window moved to another chamber may also be turned), the Pearson
correlation of the two maps after removing (a) a constant, (b) a constant, a tilt and a full quadratic.  (b) removes the dish that every horizontal
chamber has, so what is left is the individual shape.

The maps contain the mesh and the cathode together.  A correlation with the own chamber therefore shows that board
and window are unchanged OR that the board dominates; it cannot by itself separate the two.

    swap_test.py [--out results/swap_test.json]
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OWN = {'A': ('A625', 'A628'), 'B': ('B',), 'C': ('C',), 'D': ('D',)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(HERE / 'results' / 'swap_test.json')); a = ap.parse_args()
    z = np.load(REPO / 'rerun/paper1_gap/audit/b1_maps.npz')
    P = np.c_[z['PU'], z['PW']]; P = P - 0.5 * (P.min(0) + P.max(0)); tree = cKDTree(P)
    step = np.median(tree.query(P, k=2)[0][:, 1])
    u, w = P.T / np.abs(P).max()
    Q = np.c_[np.ones_like(u), u, w, u * u, u * w, w * w]

    def clean(m, quad):
        ok = np.isfinite(m)
        B = Q if quad else Q[:, :1]
        return np.where(ok, m - B @ np.linalg.lstsq(B[ok], m[ok], rcond=None)[0], np.nan)
    ori = {}
    for mir in (0, 1):
        for k in range(4):
            R = np.linalg.matrix_power(np.array([[0, -1], [1, 0]]), k) @ np.diag([1 - 2 * mir, 1])
            d, i = tree.query(P @ R.T); ori[f'{"m" if mir else "r"}{90 * k}'] = np.where(d < 0.75 * step, i, -1)
    out = []
    for quad in (False, True):
        for arm in 'ABCD':
            for samp in ('late', 'cosmic'):
                n = clean(z[f'nTOF_{arm}_{samp}'], quad)
                for b in ('A625', 'A628', 'B', 'C', 'D', 'E623', 'E624'):
                    m = clean(z[f'bench_{b}'], quad)
                    for o, i in ori.items():
                        mm = np.where(i >= 0, m[i], np.nan); ok = np.isfinite(mm) & np.isfinite(n)
                        out.append(dict(quad_removed=quad, arm=arm, sample=samp, bench=b, ori=o, n=int(ok.sum()),
                                        r=float(np.corrcoef(n[ok], mm[ok])[0, 1])))
    import pandas as pd
    T = pd.DataFrame(out)
    for q in (False, True):
        for s in ('late', 'cosmic'):
            g = T[(T.quad_removed == q) & (T['sample'] == s)]
            print(f'\n== {s}, quadratic removed {q}: r as mounted'); print(g[g.ori == 'r0'].pivot(index='arm', columns='bench', values='r').round(2).to_string())
            b = g.loc[g[g.ori != 'r0'].groupby(['arm', 'bench']).r.idxmax()]
            print('   best of the 7 other orientations'); print(b.assign(v=b.r.round(2).astype(str) + ' ' + b.ori).pivot(index='arm', columns='bench', values='v').to_string())
    Path(a.out).parent.mkdir(exist_ok=True); json.dump(dict(step=float(step), rows=out), open(a.out, 'w'))


if __name__ == '__main__':
    main()
