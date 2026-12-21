#!/usr/bin/env python3
"""sps_gasdp_refit.py [--rows ...] [--jobs 14] [--check] -- the five CO2 known-angle rows of tab:tiers refitted at the
beam gas's own diffusion.

The rows of tab:tiers (run57 d550..d700, run59) were fitted in the pass with chamber E's BENCH Dp = 0.020 mm/sqrt(ns).
Magboltz gives 0.0049-0.0054 for the beam gas (hits_daq/sps_resim.gas_dp).  This script refits every inclined (Y) plane of
the hits-DAQ window pickles with the pass fitter at the gas Dp (everything else as the pass) and writes
  $WORK_DATA/paper2_update/ws7/sps_gasdp/sps_<key>.pkl      the same pickle, Y planes only, with p0, w, t0, q, M, chi2 new
  .../bundle_<key>/calib_bundle                              chamber E's bundle with that Dp (for h2c_run.py)
--check refits 200 planes at 0.020 first and compares w with the pass (must agree).
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
HD = os.path.join(REPO, 'papers', 'paper2', 'hits_daq')
sys.path[:0] = [HD, REPO, os.path.join(REPO, 'rerun', 'model_audit')]
WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
SPS = os.path.join(WORK, 'paper2_hits', 'sps')
BUNDLE = os.path.join(WORK, 'paper2_hits', 'bundles', 'det4', 'calib_bundle')
OUT = os.path.join(WORK, 'paper2_update', 'ws7', 'sps_gasdp')
ROWS = ('run57_rot25_co2__d550', 'run57_rot25_co2__d600', 'run57_rot25_co2__d650', 'run57_rot25_co2__d700', 'run59_co2__co2')
SAT = 3550.0
G = {}


def init(meta, K):
    import sps_dp_scan as S
    S.init(BUNDLE, meta, K, [])
    G.update(S.G)


def one(a):
    p, dp = a
    wm, wr, cal = G['wm'], G['wr'], G['cal']
    W = np.asarray(p['W'], float)
    P = dict(W=W, noise=np.asarray(p['noise'], float), pos=np.asarray(p['pos'], float), ch=np.asarray(p['ch'], int),
             missing=np.asarray(p['censor'], bool) & (W < SAT))
    hy = dict(cal.hyper, Dp=dp)
    try:
        f = wr.fit_plane(P, p['view'], cal, hyper=hy)
    except Exception:
        return None
    if f is None or not np.isfinite(f.w) or getattr(f, '_q', None) is None:
        return None
    M = wm.model_waveforms(p['view'], np.asarray(p['pos'], float), f.p0, f.w, f.t0, f._q, hy) * np.asarray(p['gain'], float)[:, None]
    return dict(p, p0=float(f.p0), w=float(f.w), t0=float(f.t0), chi2=float(f.chi2), dof=int(f.dof),
                q=np.asarray(f._q, np.float32), M=M.astype(np.float32), tan_fit=np.nan, w_pass=p['w'], chi2_pass=p['chi2'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default=','.join(ROWS))
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--every', type=int, default=3, help='every n-th plane (d550 was run on all; the comparison is paired)')
    a = ap.parse_args()
    import sps_resim
    os.makedirs(OUT, exist_ok=True)
    for key in a.rows.split(','):
        D = pickle.load(open(os.path.join(SPS, f'sps_{key}.pkl'), 'rb'))
        meta = D['meta']
        Y = [p for p in D['planes'] if p['view'] == 'y' and p.get('q') is not None][::a.every]
        g = sps_resim.gas_dp(meta, D['planes'])
        dp = round(float(g['Dp']), 5)
        K = len(Y[0]['q'])
        with mp.Pool(a.jobs, initializer=init, initargs=(meta, K)) as pool:
            if a.check:
                r = pool.map(one, [(p, 0.020) for p in Y[:200]], chunksize=4)
                rel = np.array([abs(x['w'] / x['w_pass'] - 1) for x in r if x is not None])
                print(f'{key}: control at 0.020, {len(rel)}/200 fitted, |w/w_pass - 1| median {np.median(rel):.1e}, '
                      f'95 % {np.percentile(rel, 95):.1e}, max {rel.max():.1e}', flush=True)
            t = time.time()
            r = pool.map(one, [(p, dp) for p in Y], chunksize=8)
        new = [x for x in r if x is not None]
        w, w0 = np.array([x['w'] for x in new]), np.array([x['w_pass'] for x in new])
        print(f'{key}: gas Dp {dp} ({len(new)}/{len(Y)} planes, {time.time() - t:.0f} s); median |w| {np.median(np.abs(w0)) * 1e3:.3f} '
              f'-> {np.median(np.abs(w)) * 1e3:.3f} um/ns ({100 * (np.median(np.abs(w)) / np.median(np.abs(w0)) - 1):+.2f} %); better chi2 on '
              f'{100 * np.mean([x["chi2"] < x["chi2_pass"] for x in new]):.0f} %', flush=True)
        meta = dict(meta, hyper=dict(meta['hyper'], Dp=dp), gas_dp=g, bundle='bench det4 bundle with Dp = the gas value')
        pickle.dump(dict(meta=meta, planes=new), open(os.path.join(OUT, f'sps_{key}.pkl'), 'wb'), protocol=4)
        b = os.path.join(OUT, f'bundle_{key}', 'calib_bundle')
        shutil.rmtree(os.path.dirname(b), ignore_errors=True)
        os.makedirs(b)
        shutil.copy(os.path.join(BUNDLE, 'arrays.npz'), b)
        B = json.load(open(os.path.join(BUNDLE, 'bundle.json')))
        B['hyper']['Dp'] = dp
        json.dump(B, open(os.path.join(b, 'bundle.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
