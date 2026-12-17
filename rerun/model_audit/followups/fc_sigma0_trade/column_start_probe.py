#!/usr/bin/env python3
"""column_start_probe.py CACHE BUNDLE HEALTH -- where does the charge column start, as t0 moves (2026-12-17)?

SPS head-on planes (every 5th of the first 400 selected per view, fc_headon_grid.select_sps).  For t0 = lead + delta
(lead = the earliest 30 % constant-fraction crossing, fc_headon_t0scan.lead_time), at sigma0 0.30 mm and Dp 0.005
(Magboltz for the SPS gas) and the LM fit's track line, it prints the median first depth bin that carries charge
(q > 0.2 x the median non-zero q), the fraction of planes whose bin 0 carries charge, and the median chi2 above each
plane's minimum over delta.  A beam track crossing the whole gap ionises next to the mesh, so bin 0 must carry charge
at the physical t0.  Run from the data directory; single process, a few minutes.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fc_headon_grid as g                                            # noqa: E402
import fc_headon_t0scan as s                                          # noqa: E402

cache, bundle, health = sys.argv[1:4]
g._init(cache, bundle, 'sps', 0.0)
from wft import model as wm
H = json.load(open(health)); E = g._EV
DL = np.arange(-600, 81, 20.0)
for v in 'xy':
    eids = [k for k in sorted(E) if g.select_sps(E[k], v, H[v]['flagged'])][:400:5]
    first, chi, cnt = [], [], 0
    for eid in eids:
        P = dict(E[eid][v]); P['W'] = np.asarray(P['W'], float)
        lead = s.lead_time(P['W'], np.asarray(P['noise'], float))
        p0i, _, t0i = wm.init_guess(P, v); r = wm.fit_plane_raw(P, v, p0i, 0.0, t0i, hyper=dict(g._CAL.hyper))
        Wp, noise, pos, sat = wm.prep_plane(P, v); h = dict(g._CAL.hyper); h[f'sigma_p0_{v}'] = 0.30; h['Dp'] = 0.005
        f, c = [], []
        for d in DL:
            t0 = lead + d
            ch, q = wm.chi2_plane(v, Wp, noise, pos, sat, r['p0'] + r['w'] * (t0 - r['t0']), r['w'], t0, h, snap_t0=False)
            q = np.asarray(q); ref = np.median(q[q > 0]) if (q > 0).any() else 1.0
            nz = np.where(q > 0.2 * ref)[0]; f.append(nz[0] if len(nz) else 99); c.append(ch)
        first.append(f); chi.append(c)
    first = np.array(first); chi = np.array(chi); chi = chi - chi.min(1, keepdims=True)
    print(f'view {v}: {len(eids)} planes')
    for j, d in enumerate(DL):
        if d % 40 == 0 or d in (-20, 20):
            print(f'  delta {int(d):5d} ns: median first charged bin {np.median(first[:, j]):4.1f}, bin 0 charged on '
                  f'{np.mean(first[:, j] == 0):.2f} of planes, median chi2 above the plane minimum {np.median(chi[:, j]):6.0f}')
