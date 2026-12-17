#!/usr/bin/env python3
"""fc_headon_t0scan.py -- the head-on sigma0 grid of fc_headon_grid.py with t0 scanned, not taken from one local fit
(2026-12-17, the October / December sigma0 discrepancy).

Why.  fc_headon_grid.py evaluates every (sigma0, Dp, D) grid point at the t0 of one reference fit (+-5 ns).  On SPS
head-on tracks t0 is free (no trigger pin at H4), and the reference fit's t0 depends on the outer solver: the
Nelder-Mead fitter of October (FITTER 'nm', unbounded in t0) and the Levenberg-Marquardt fitter adopted on 2026-10-28
(commit 3597bcc9, FITTER 'lm', t0 kept within +-180 ns of the start) land on a different t0 on 70-90 % of planes.  Since
sigma0 trades with the drift diffusion through the drift time, the t0 label moves sigma0.

What this does.  Per selected plane (same selection and order as fc_headon_grid.py): the LM reference fit and the NM
reference fit (both at the REF hyper point), the event's model-free leading edge (earliest 30 % constant-fraction
crossing on strips above 8 sigma, wft.calibrate._cf_lead), and then the full grid S0 x DP x DV at every t0 = lead + delta
for delta on DELTAS (default -300 ... +40 ns; --full: 40 ns steps from -1400 to -400 ns and 20 ns steps to +200 ns),
and at each fitter's own reference point (G_lm: the LM fit's p0, w, t0; G_nm: the NM fit's).  The track line in (time, position) is kept fixed while t0 moves: p0(t0) = p0_ref + w_ref (t0 -
t0_ref), w = w_ref (the LM fit).  Output per plane: G[delta, s0, dp, dv], G_lm and G_nm [s0, dp, dv] (float32) and the reference fits.  The analysis
(t0scan_analysis.py) then takes sigma0 at the LM or NM reference point, at fixed delta, and with t0 profiled over
the scanned deltas (the minimum per plane and grid point).

    fc_headon_t0scan.py --cache sps_run71_raw700.pkl --bundle calib_bundle --health health.json --view x \
        --chunk I N --out o.pkl
"""
import argparse, json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fc_headon_grid as g                                            # noqa: E402  (sets sys.path to the repo)

DELTAS_FULL = np.r_[np.arange(-1400.0, -400.0, 40.0), np.arange(-400.0, 201.0, 20.0)]   # t0 - lead [ns], 56 values
DELTAS_SHORT = np.array([-300.0, -200.0, -140.0, -100.0, -60.0, -40.0, -20.0, 0.0, 20.0, 40.0])   # --short (default)
DELTAS = DELTAS_SHORT


def lead_time(W, noise):
    from wft.calibrate import _cf_lead
    good = W.max(1) > 8.0 * np.maximum(noise, 1.0)
    tl = np.array([_cf_lead(W[i], sns=60.0) for i in np.where(good)[0]])
    tl = tl[np.isfinite(tl)]
    return float(tl.min()) if len(tl) else np.nan


def one(eid, v):
    from wft import model as wm
    e = g._EV[eid]
    P = dict(e[v]); P['W'] = np.asarray(P['W'], float)
    if P['W'].shape[1] != wm.NSAMP:
        wm.set_nsamp(P['W'].shape[1])
    hy = dict(g._CAL.hyper)
    p0i, _, t0i = wm.init_guess(P, v)
    ref = {}
    for fitter in ('lm', 'nm'):
        wm.FITTER = fitter
        try:
            r = wm.fit_plane_raw(P, v, p0i, 0.0, t0i, hyper=hy)
        except Exception:
            r = None
        ref[fitter] = None if r is None else dict(p0=r['p0'], w=r['w'], t0=r['t0'], chi2=r['chi2'], dof=r['dof'])
    wm.FITTER = 'lm'
    if ref['lm'] is None or not np.isfinite(ref['lm']['chi2']):
        return None
    lead = lead_time(P['W'], np.asarray(P['noise'], float))
    if not np.isfinite(lead):
        return None
    Wp, noise, pos, sat = wm.prep_plane(P, v)
    p0r, wr, t0r = ref['lm']['p0'], ref['lm']['w'], ref['lm']['t0']
    DP = g.DP_SPS
    # the grid at each fitter's own reference point (p0, w, t0), exactly as fc_headon_grid.one but without the +-5 ns
    lines = [(p0r + wr * (lead + dl - t0r), wr, lead + dl) for dl in DELTAS]
    lines.append((p0r, wr, t0r))
    nm = ref['nm'] if ref['nm'] is not None and np.isfinite(ref['nm']['chi2']) else ref['lm']
    lines.append((nm['p0'], nm['w'], nm['t0']))
    G = np.full((len(lines), len(g.S0), len(DP), len(g.DV)), np.inf, np.float32)
    for i, s in enumerate(g.S0):
        for j, dp in enumerate(DP):
            for k, d in enumerate(g.DV):
                h = dict(hy); h[f'sigma_p0_{v}'] = float(s); h['Dp'] = float(dp)
                if v == 'y':
                    h['rc_D_y'] = float(d)
                else:
                    h['rc_D_x'] = 0.0; h['rcb_D_x'] = float(d)
                for m, (p0m, wm_, t0m) in enumerate(lines):
                    c, _ = wm.chi2_plane(v, Wp, noise, pos, sat, p0m, wm_, t0m, h, snap_t0=False)
                    G[m, i, j, k] = c
    return dict(eid=int(eid), view=v, G=G[:len(DELTAS)], G_lm=G[-2], G_nm=G[-1], lead=lead, t0i=t0i, ref=ref,
                amax=float(P['W'].max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True); ap.add_argument('--bundle', required=True)
    ap.add_argument('--health', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--view', choices=['x', 'y'], required=True)
    ap.add_argument('--nev', type=int, default=800); ap.add_argument('--chunk', type=int, nargs=2, default=None)
    ap.add_argument('--limit', type=int, default=0, help='test: only the first N planes of the chunk')
    ap.add_argument('--full', action='store_true', help='56 t0 values from lead-1400 to lead+200 ns (slow: ~10 min/plane)')
    a = ap.parse_args()
    global DELTAS
    if a.full:
        DELTAS = DELTAS_FULL
    g._init(a.cache, a.bundle, 'sps', 0.0)
    H = json.load(open(a.health))
    E = g._EV; v = a.view
    # the selection of fc_headon_grid.main (both views counted in one pass, so the per-view order is the same)
    n = {'x': 0, 'y': 0}; eids = []
    for eid in sorted(E):
        vs = [w for w in 'xy' if n[w] < a.nev and g.select_sps(E[eid], w, H[w]['flagged'])]
        for w in vs:
            n[w] += 1
        if v in vs:
            eids.append(eid)
    if a.chunk:
        eids = eids[a.chunk[0]::a.chunk[1]]
    if a.limit:
        eids = eids[:a.limit]
    print(f'{os.path.basename(a.cache)} view {v}: {len(eids)} planes in this job', flush=True)
    rows = []
    for i, eid in enumerate(eids):
        r = one(eid, v)
        if r is not None:
            rows.append(r)
        if i % 10 == 0:
            print(f'  {i}/{len(eids)}', flush=True)
    pickle.dump(dict(S0=g.S0, DP=g.DP_SPS, DV=g.DV, DELTAS=DELTAS, box_w=g.BOX_W, ref_hyper=g.REF_SPS, args=vars(a),
                     rows=rows), open(a.out, 'wb'), protocol=4)
    print('wrote', a.out, len(rows), flush=True)


if __name__ == '__main__':
    main()
