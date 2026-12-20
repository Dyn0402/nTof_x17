#!/usr/bin/env python3
"""headon_T.py -- the n_TOF column duration T against the track slope (beam-off cosmics), same box fit as vt_table.py.

The bench gap is g = v_ang x T with T from head-on tracks.  The n_TOF v(t) table uses every clean track, and T grows with |tan|
there.  For each |tan| class the per-sub-run stacks are fitted and compared with the sub-run's own all-track T, so the
drift of v(t) cancels.  tan = the track's tangent in the fitted view (the pass's tan_theta).

    headon_T.py --vt DIR(run_<r>/<sub>/vt_*.npz) [--out results/headon_T.json]
"""
import argparse, collections, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[3]
sys.path[:0] = [str(REPO), str(REPO / 'rerun/model_audit/followups/fa_gas_v_tilt'), str(REPO / 'rerun/ntof/vt')]
BINS = [(0, .06), (0, .1), (.1, .2), (.2, .3), (.3, .5)]
MIN = {'A': 60, 'C': 60, 'D': 40}


def job(a):
    arm, key, files = a
    import colsum, vt_table as V
    colsum.T0_GRID, colsum.T_GRID = np.arange(-300., 900.1, 5.), np.arange(300., 1500.1, 5.)
    _, grid, tm = V.bundle_facts(arm); g = colsum.GridFit(colsum.Kern(grid, tm), 20)
    Z = [np.load(f) for f in files]; out = []
    for p in 'xy':
        S, t = [], []
        for z in Z:
            if not len(z['eid']): continue
            ok = ~z[f'{p}_sat'].astype(bool) & (z[f'{p}_nsig'] >= 5) & (z[f'{p}_ncl'] == 1); S.append(z[f'{p}_S'][ok]); t.append(np.abs(z[f'{p}_tan_pass'][ok]))
        if not S: continue
        S, t = np.concatenate(S).astype(float), np.concatenate(t); S = S / np.maximum(S.max(1, keepdims=True), 1.)
        f = lambda m: g.fit(np.median(S[m], axis=0))[:2] if m.sum() >= MIN[arm] else (np.nan, np.nan)
        a0, T0 = f(np.ones(len(t), bool)); r = dict(arm=arm, sub=key, view=p, n=len(t), T=T0, t0=a0, mean_tan=float(t.mean()))
        for lo, hi in BINS:
            m = (t >= lo) & (t < hi); r[f't0_{lo}_{hi}'], r[f'T_{lo}_{hi}'] = f(m); r[f'n_{lo}_{hi}'] = int(m.sum())
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--vt', required=True); ap.add_argument('--out', default=str(HERE / 'results/headon_T.json')); a = ap.parse_args()
    G = collections.defaultdict(list)
    for f in glob.glob(f'{a.vt}/run_*/*/vt_*.npz'):
        p = f.split('/'); run = p[-3]; arm = f[-5]
        if run in ('run_145', 'run_116', 'run_139'): key = 'beam:' + run
        else: key = f'{run}/{p[-2]}' if arm != 'D' else run
        G[arm, key].append(f)
    import pandas as pd
    with ProcessPoolExecutor(6) as ex: R = pd.DataFrame(sum(ex.map(job, [(k[0], k[1], v) for k, v in sorted(G.items())], chunksize=4), []))
    R.to_csv(str(a.out).replace('.json', '.csv'), index=False); res = {}
    for (arm, v), d in R.groupby(['arm', 'view']):
        for samp, e in (('cosmic', d[~d['sub'].str.startswith('beam')]), ('beam', d[d['sub'].str.startswith('beam')])):
            if not e['T'].notna().any(): continue
            o = dict(T_median=float(np.average(e['T'].dropna(), weights=e.n[e['T'].notna()])), mean_tan=float(np.average(e.mean_tan, weights=e.n)), n=int(e.n.sum()))
            for lo, hi in BINS:
                q = (e[f'T_{lo}_{hi}'] / e['T']); ok = q.notna(); w = e[f'n_{lo}_{hi}'][ok]
                if ok.any():
                    m = float(np.average(q[ok], weights=w)); o[f'{lo}-{hi}'] = [round(m, 4), round(float(np.sqrt(np.average((q[ok] - m) ** 2, weights=w) / max(ok.sum() - 1, 1))), 4), int(ok.sum())]
            res[f'{arm}{v}_{samp}'] = o; print(arm, v, samp, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in o.items()})
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
