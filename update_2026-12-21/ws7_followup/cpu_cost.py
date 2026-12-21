#!/usr/bin/env python3
"""cpu_cost.py bench|beam x|y [--n 24] [--n-h2c 8] -- CPU time per plane of the three reconstructions of Paper II sec. 6 (audit R10).

One process, one thread, the production settings, on every k-th plane of the hits-DAQ window pickles, one view per call:
  hit line       emulate.dream (hit finding on the window) + the amplitude-weighted line (tiers.ladder_u)
  hit-list fit   h2c.H2C.fit, family dream, as h2c_run.py (Nelder-Mead, up to 3 starts of 500 evaluations; not optimised)
  waveform fit   wft.reco.fit_plane with the row's calibration
bench = chamber A Run 1 (32 samples, 24 depth bins), beam = chamber E run 57 d600 (64 samples, 55 depth bins).
CPU time is time.process_time.  Run it on an idle machine: cpu frequency and cache sharing change it by tens of per cent.
"""
import argparse
import json
import os
import pickle
import sys
import time

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
HD = os.path.join(REPO, 'papers', 'paper2', 'hits_daq')
sys.path[:0] = [HD, REPO, os.path.join(REPO, 'rerun', 'model_audit')]
W = os.environ.get('WORK_DATA', '/media/ucla/work')
SETS = dict(bench=(f'{W}/paper2_hits/windows/sat_det3_p0of4.pkl', f'{W}/paper2_hits/bundles/det3/calib_bundle', 28.1),
            beam=(f'{W}/paper2_hits/sps/sps_run57_rot25_co2__d600.pkl', f'{W}/paper2_hits/bundles/det4/calib_bundle', 28.6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=tuple(SETS))
    ap.add_argument('view', choices=('x', 'y'))
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--n-h2c', type=int, default=8)
    a = ap.parse_args()
    import emulate as E
    import sps_dp_scan as S
    from h2c import H2C
    from tiers import ladder_u
    from wft import model as wm, reco as wr
    from wft.calib import CalibrationBundle
    f, bundle, gap = SETS[a.which]
    D = pickle.load(open(f, 'rb'))
    meta, P = D['meta'], [p for p in D['planes'] if p.get('q') is not None]
    K = len(P[0]['q'])
    if a.which == 'beam':
        S.init(bundle, meta, K, [])
        cal = S.G['cal']
    else:
        cal = CalibrationBundle.load(bundle)
        wm.use_calibration(cal)
        wm.set_depth_bins(K)
    P = [p for p in P if p['view'] == a.view]
    sel = P[::max(len(P) // a.n, 1)][:a.n]
    fit = {}
    for v in a.view:
        h = H2C(wm, dict(cal.hyper), v, 'dream', gap, float(cal.v_drift), K, t_rise=700.0, s_t=15.0)
        h.learn_offsets([p for p in P if p['view'] == v], n=30)
        fit[v] = h
    t = dict(hit_line=[], waveform_fit=[], hit_list_fit=[])
    dw, nev = [], []
    for i, p in enumerate(sel):
        Wv, nz, pos = p['W'].astype(float), p['noise'].astype(float), p['pos'].astype(float)
        c = time.process_time()
        obs = E.dream(Wv, nz)
        u, _ = ladder_u(pos, obs['t'], obs['a'], weighted=True)
        t['hit_line'].append(time.process_time() - c)
        pl = dict(W=Wv, noise=nz, pos=pos, ch=np.asarray(p['ch'], int), missing=np.asarray(p['censor'], bool) & (Wv < 3550.0))
        kw = {} if a.which == 'beam' else dict(t0_prior=p['t0_prior'])
        c = time.process_time()
        r = wr.fit_plane(pl, p['view'], cal, **kw)
        t['waveform_fit'].append(time.process_time() - c)
        if r is not None:
            dw.append(abs(r.w - p['w']))
        if i < a.n_h2c:
            c = time.process_time()
            q = fit[p['view']].fit(pos, p['gain'].astype(float) if 'gain' in p else np.ones(len(nz)), nz, obs, u)
            t['hit_list_fit'].append(time.process_time() - c)
            nev.append(None if q is None else q['nfev'])
    o = dict(n_samples=int(P[0]['W'].shape[1]), depth_bins=K, strips_med=float(np.median([p['W'].shape[0] for p in sel])),
             w_vs_table_med=float(np.median(dw)), cpu=[l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0],
             load=os.getloadavg()[0], **{k: dict(n=len(v), mean_s=float(np.mean(v)), median_s=float(np.median(v))) for k, v in t.items()})
    json.dump(o, open(os.path.join(HERE, 'results', f'cpu_cost_{a.which}_{a.view}.json'), 'w'), indent=1)
    print(json.dumps(o))


if __name__ == '__main__':
    main()
