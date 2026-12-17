#!/usr/bin/env python3
"""ref_t0_probe.py REPO CACHE BUNDLE HEALTH OUT [--nev N] -- the bisection probe of 2026-12-17.

Runs only the reference fit of fc_headon_grid.one (REF hyper, free t0) on the first N selected SPS head-on events, with
the wft package of REPO (a git worktree at the commit under test).  Writes an npz of eid, view, p0, w, t0, chi2, the
start t0i and the fitter name.  Comparing its t0 with the t0 stored in the October and December grid outputs tells
which code produced which.  WFT_DIAG=model.FITTER=nm selects the old fitter on new code."""
import argparse, json, os, pickle, sys
import numpy as np
ap = argparse.ArgumentParser()
for k in ('repo', 'cache', 'bundle', 'health', 'out'):
    ap.add_argument(k)
ap.add_argument('--nev', type=int, default=150); ap.add_argument('--views', default='xy')
ap.add_argument('--stride', type=int, default=1)
a = ap.parse_args()
sys.path.insert(0, a.repo)
from wft.calib import CalibrationBundle
from wft import model as wm
REF_SPS = dict(sigma_p0_x=0.29, sigma_p0_y=0.32, Dp=0.008, rc_D_y=2.2e-4)
E = pickle.load(open(a.cache, 'rb')); H = json.load(open(a.health))
cal = CalibrationBundle.load(a.bundle)
for k in [k for k in cal.hyper if k.startswith('sigma_p0_prof')]:
    cal.hyper[k] = []
cal.dead, cal.hot = {}, {}; cal.hyper.update(REF_SPS)
wm.ZS_CENSOR = True
wm.use_calibration(cal); wm.set_depth_bins(60); wm.set_nsamp(64); wm.COL_GUARD = 0.01

def sel(e, v):
    W = np.asarray(e[v]['W']); ch = np.asarray(e[v]['ch'])
    if W.shape[0] != 9: return False
    pk = W.max(1); c = int(np.argmax(pk))
    if abs(c - 4) > 1 or not (250 <= pk[c] <= 3200): return False
    return not np.isin(ch[max(c - 3, 0):c + 4], H[v]['flagged']).any()

rows = []; n = {v: 0 for v in a.views}; i = 0
for eid in sorted(E):
    vs = [v for v in a.views if n[v] < 800 and sel(E[eid], v)]
    if not vs: continue
    for v in vs: n[v] += 1
    i += 1
    if (i - 1) % a.stride or len(rows) >= a.nev * len(a.views): continue
    for v in vs:
        P = dict(E[eid][v]); P['W'] = np.asarray(P['W'], float)
        if P['W'].shape[1] != wm.NSAMP: wm.set_nsamp(P['W'].shape[1])
        p0i, _, t0i = wm.init_guess(P, v)
        r = wm.fit_plane_raw(P, v, p0i, 0.0, t0i, hyper=dict(cal.hyper))
        rows.append((eid, 'xy'.index(v), r['p0'], r['w'], r['t0'], r['chi2'], t0i))
R = np.array(rows, float)
np.savez(a.out, eid=R[:, 0].astype(int), view=R[:, 1].astype(int), p0=R[:, 2], w=R[:, 3], t0=R[:, 4], chi2=R[:, 5], t0i=R[:, 6],
         fitter=getattr(wm, 'FITTER', 'nm'))
print('wrote', a.out, len(R), 'fitter', getattr(wm, 'FITTER', 'nm'))
