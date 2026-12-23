#!/usr/bin/env python3
"""SUPERSEDED 2026-12-23 by ../gaps/ (f_box = 1.029 has the wrong sign; the box fit reads 2-4 % short in simulation).
insitu_gaps.py -- the drift gap of A, C, D at n_TOF for both chamber distances, against the last bench mounting.

    g = v_ang x T_headon,   v_ang = kw x kappa x v_t,   v_t = GAP / T_box     (GAP = vt_table.GAP: 28.08 / 28.0 / 29.44 mm)
    =>  g = kappa x kw x GAP x (T_headon / T_all) / (T_box / T_stack)

kappa: fitted / true tangent on the cosmic lines over v_t / v_bundle.  It is the only term that knows the chamber distance
(A-C: vt_kappa.json of each distance; D: the B-D lines, whose true slope is scaled from the distance they were built with).
kw: the bundle's, which the reconstructed tangent already contains and kappa does not.  (MESH_DISTANCE.md and the earlier notes read
30 x kappa as the gap.  That is wrong twice: v_t is GAP / T and not 30 mm / T, and kw is missing.)
T_headon / T_all: headon_T.py.  T_box / T_stack: the box fit of the n_TOF v(t) against the bench's stack fit on the same
rows of chamber A's drift scan (fa_gas_v_tilt/REPORT.md: 30 mm / T; gas.json).

    insitu_gaps.py --kappa-old DIR --kappa-new DIR --bd-lines bd_lines.parquet [--out results/insitu_gaps.json]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[3]
GAP = {'A': 28.08, 'C': 28.0, 'D': 29.44}
DIST = {'old': 30.1, 'new': 35.1}
BOX = {500: 30e3 / 18.8, 700: 30e3 / 26.6, 900: 30e3 / 34.3, 1000: 30e3 / 37.4, 1100: 30e3 / 38.9}   # det3, REPORT.md
STACK = {500: (1592, 186), 700: (1121, 19), 900: (820, 30), 1000: (767, 12), 1100: (757, 18)}          # gas.json, S4
SIG_MOUNT, SIG_T = 0.5, 0.02      # mounting-to-mounting spread of a gap [mm]; residual T-definition systematic (relative)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--kappa-old', required=True); ap.add_argument('--kappa-new', required=True); ap.add_argument('--bd-lines', required=True)
    ap.add_argument('--bd-wstrip', type=float, default=30.1); ap.add_argument('--out', default=str(HERE / 'results/insitu_gaps.json')); a = ap.parse_args()
    K = {'old': json.load(open(f'{a.kappa_old}/vt_kappa.json'))['kappa'], 'new': json.load(open(f'{a.kappa_new}/vt_kappa.json'))['kappa']}
    B = pd.read_parquet(a.bd_lines); rng = np.random.default_rng(1)
    for v, p, o in (('x', 'z', 'y'), ('y', 'y', 'z')):
        m = (B[f'res_{o}'].abs() < .1) & (B[f'res_{p}'].abs() < .15) & B[f'j{p}'].abs().between(.15, .45)
        j, r = B.loc[m, f'j{p}'].to_numpy(), B.loc[m, f'res_{p}'].to_numpy()
        f = lambda i: np.polyfit(j[i], r[i] + j[i], 1, w=None)[0]     # slope, free offset (a tilt is not a scale)
        s, e = f(np.arange(len(j))), np.std([f(rng.integers(0, len(j), len(j))) for _ in range(300)])
        for d, w in DIST.items():
            c = (2 * 204. + 2 * w) / (2 * 204. + 2 * a.bd_wstrip); K[d][f'D{v}'] = dict(kappa=s * c, err=e * c, n=int(m.sum()))
    H = json.load(open(HERE / 'results/headon_T.json'))
    q = np.array([[BOX[v] / STACK[v][0], STACK[v][1] / STACK[v][0]] for v in BOX]); w = 1 / (q[:, 1] ** 2 + .01 ** 2); fb, fbe = float((w * q[:, 0]).sum() / w.sum()), float(w.sum() ** -.5)
    S = pd.read_csv(REPO / 'rerun/paper1_gap/audit/gaps_all/gaps_summary.csv').set_index('chamber'); rows = []
    for arm in 'ACD':
        ho = [(H[f'{arm}{v}_cosmic'][b][0], H[f'{arm}{v}_cosmic'][b][1]) for v in 'xy' for b in ('0-0.1', '0.1-0.2') if f'{arm}{v}_cosmic' in H and b in H[f'{arm}{v}_cosmic']]
        ww = np.array([1 / (e ** 2 + .01 ** 2) for _, e in ho]); fh = float((ww * [x for x, _ in ho]).sum() / ww.sum())
        kw = json.load(open(f'/media/ucla/work/ntof_pass1/bundles/pf/{arm}_E2_cos/bundle.json')); kw = kw.get('kw') or kw['angle_constants']['kw']
        for d in DIST:
            g = [K[d][f'{arm}{v}']['kappa'] * kw[v] * GAP[arm] * fh / fb for v in 'xy']; ge = np.hypot(np.mean([K[d][f'{arm}{v}']['err'] for v in 'xy']) * GAP[arm], SIG_T * np.mean(g))
            b, be = S.loc[arm, 'stack'], S.loc[arm, 'stack_err']
            rows.append(dict(arm=arm, distance=d, w_strip=DIST[d], kappa_x=K[d][f'{arm}x']['kappa'], kappa_y=K[d][f'{arm}y']['kappa'], kw_x=kw['x'], kw_y=kw['y'], f_headon=fh, f_box=fb,
                             gap_x=g[0], gap_y=g[1], gap=np.mean(g), gap_err=ge, bench=b, bench_err=be, bench_geom=S.loc[arm, 'geom'], diff=np.mean(g) - b, diff_err=float(np.sqrt(ge ** 2 + be ** 2 + SIG_MOUNT ** 2))))
    R = pd.DataFrame(rows); print(R.round(3).to_string(index=False)); print('T_box/T_stack', round(fb, 3), round(fbe, 3), '| bench B', S.loc['B', 'stack'].round(2))
    json.dump(dict(rows=rows, f_box=fb, f_box_err=fbe, kappa=K), open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
