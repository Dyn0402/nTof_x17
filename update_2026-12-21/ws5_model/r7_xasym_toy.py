#!/usr/bin/env python3
"""r7_xasym_toy.py -- R7 of the Paper II audit (2026-12-21): the cost of the unmodelled X asymmetry on the PASS-1
model of chamber A (det3), in place of the retired r06 copy-kernel bundle of cloud_basics/xasym_toy.py (FINDINGS §43).

What changed against xasym_toy.py:
  - model: the pass-1 golden bundle of chamber A (physical RC kernel, sigma0 0.30 mm, Dp 0.023, rc_D_y 3.8e-4,
    v 35.8 mm/us; EOS Analysis_pass1/.../mx17_3/wft/calib_bundle) and its calibration cache (wft/calib/c1/cache.pkl);
  - t0: pinned, as pass 1 does: the truth t0 is the bundle latency t0_abs[x][ftst] and every fit carries the bundle
    prior (sigma 0.05 ns) at that t0;
  - fitter: the production one, wft.reco._fit_once (init_guess, pivot/global start, LM fitter);
  - arms: sym (closure), inj- and inj+ (the copy onto the lower / upper neighbour).
Unchanged: the injection (a copy of each strip's prompt pulse onto ONE neighbour, a = 0.13 x, delayed 114 ns, the
measured -1 minus +1 stacked pulse of FINDINGS §42), the truth (M3 reference p0 and tan), the charge profile (a
ref-pinned fit of the real event), the noise (each strip's own sigma) and the ADC ceiling, and the summaries.

    r7_xasym_toy.py --bundle A_bundle --cache A_c1_cache.pkl --out r7_xasym_A.json [--max-ev 400] [--seeds 2]
"""
import argparse, json, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path[:0] = [REPO, os.path.join(REPO, 'sps_beam_test_26', 'analysis', 'cloud_basics')]
import xasym_toy as xt                                              # noqa: E402  (inj_matrix, s68, summarise, paired)

ARMS = {'sym': (None, 0, None), 'inj-': (None, -1, None), 'inj+': (None, +1, None)}
xt.ARMS = ARMS
_EV = None; _BUNDLE = None


def _init(cache, bundle):
    global _EV, _BUNDLE
    from wft.calib import CalibrationBundle
    from wft import model as wm
    _EV = pickle.load(open(cache, 'rb'))
    _BUNDLE = CalibrationBundle.load(bundle)
    wm.use_calibration(_BUNDLE)
    wm.set_depth_bins(int(_BUNDLE.n_depth_bins))


def one(payload):
    eid, a, delay, seeds = payload
    from wft import model as wm, reco as wr
    ev = _EV[eid]
    P = ev['x']
    W = np.asarray(P['W'], float)
    if W.shape[1] != wm.NSAMP:
        wm.set_nsamp(W.shape[1])
    order = np.argsort(P['pos'])
    P = {k: np.asarray(v)[order] for k, v in P.items()}
    v = float(wm.CAL.v_drift)
    h0 = dict(wm.HYPER)
    p0r, tr = float(ev['ref_mesh_x']), float(ev['tan_x'])
    if not (np.isfinite(p0r) and np.isfinite(tr)):
        return eid, None
    wr_ = tr * v * 1e-3
    ta = _BUNDLE.t0_abs['x']; ft = int(ev.get('ftst_x', 0))
    t0 = float(ta[ft] if ft in ta else ta[str(ft)])          # the pinned latency of pass 1
    sig = float(_BUNDLE.t0_prior_sigma)
    try:
        r = wm.fit_plane_raw(P, 'x', p0r, wr_, t0, hyper=h0, fix_p0w=(p0r, wr_), t0_prior=(t0, sig))
    except Exception:
        return eid, None
    if r['q'] is None or not np.isfinite(r['chi2']):
        return eid, None
    q, t0 = np.asarray(r['q'], float), float(r['t0'])
    tc = t0 + float(np.sum(q * wm.UK) / np.sum(q))
    pos = np.asarray(P['pos'], float)
    g = wm.GAIN['x'][np.asarray(P['ch'], int)]
    noise = np.maximum(np.asarray(P['noise'], float), 3.0)
    out = dict(tr=tr, p0r=p0r, qsum=float(q.sum()), arms={})
    j_c = int(np.argmax((wm.build_matrix('x', pos, p0r, wr_, t0, h0) @ q).reshape(len(pos), wm.NSAMP).max(1)))
    for name, (_s, side, _f) in ARMS.items():
        M = wm.build_matrix('x', pos, p0r, wr_, t0, h0)
        if side:
            M = M + xt.inj_matrix(pos, p0r, wr_, t0, h0, a, delay, side)
        clean = (M @ q).reshape(len(pos), wm.NSAMP) * g[:, None]
        Q = np.clip(clean / g[:, None], 0, None).sum(1)
        j = j_c
        aq = float((Q[j - 1] - Q[j + 1]) / (Q[j - 1] + Q[j + 1])) if 0 < j < len(Q) - 1 else float('nan')
        res = []
        for s in range(seeds):
            rng = np.random.default_rng((eid * 1000 + s) * 7 + len(name))
            Pn = dict(P); Pn['W'] = np.minimum(clean + rng.normal(0, noise[:, None], clean.shape), wm.SAT)
            try:
                f = wr._fit_once(Pn, 'x', h0, (t0, sig))
            except Exception:
                continue
            if f is None or not np.isfinite(f['chi2']):
                continue
            res.append(dict(tan=float(f['w'] * 1e3 / v), p0=float(f['p0']), chi2=float(f['chi2'] / max(f['dof'], 1)),
                            dt0=float(f['t0'] - t0),
                            dxc=float(f['p0'] + f['w'] * (tc - f['t0']) - (p0r + wr_ * (tc - t0)))))
        out['arms'][name] = dict(aq=aq, fits=res)
    return eid, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', required=True); ap.add_argument('--cache', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=2); ap.add_argument('--a', type=float, default=0.13)
    ap.add_argument('--delay', type=float, default=114.0); ap.add_argument('--max-ev', type=int, default=400)
    ap.add_argument('--jobs', type=int, default=5)
    p = ap.parse_args()
    ev = pickle.load(open(p.cache, 'rb'))
    ids = [e for e in sorted(ev) if 'x' in ev[e] and np.isfinite(ev[e].get('tan_x', np.nan))][:p.max_ev]
    del ev
    with ProcessPoolExecutor(p.jobs, initializer=_init, initargs=(p.cache, p.bundle)) as pool:
        res = dict(pool.map(one, [(e, p.a, p.delay, p.seeds) for e in ids], chunksize=4))
    S = xt.summarise(res)
    pairs = {f'{b} vs {a}': xt.paired(res, a, b) for a, b in (('sym', 'inj-'), ('sym', 'inj+'))}
    print(f'chamber A X toy (pass-1 model, pinned t0): {sum(1 for r in res.values() if r)} events x {p.seeds} seeds')
    for k, s in S.items():
        print(f'  {k:6s} n {s["n"]:5d} bad {s["n_bad"]:3d}  bias {s["bias_deg"]:+.4f}  s68 {s["s68_deg"]:.4f} deg  '
              f'x(tc) {s["dxc_um"]:+6.1f} um  chi2 {s["chi2_median"]:.2f}  aQ head-on {s["aq_headon"]}')
        print('         by tan: ' + '  '.join(f'[{b["lo"]:+.2f},{b["hi"]:+.2f}) {b["bias"]:+.3f}' for b in s['bins'] if b['n']))
    for k, d in pairs.items():
        print(f'  paired {k:12s} n {d["n"]} dtheta {d["dtheta_median"]:+.4f} +- {d["dtheta_err"]:.4f} (s68 {d["dtheta_s68"]:.4f}); '
              f'|tan|<0.05 {d["dtheta_headon"]:+.4f} +- {d["dtheta_headon_err"]:.4f} (n {d["n_headon"]}); '
              f'x(tc) {d["dxc_median_um"]:+.1f} um; daQ {d["d_aq_mean"]:+.3f}')
    slim = {k: {kk: vv for kk, vv in s.items() if kk not in ('dth', 'tr', 'dp', 'dxc')} for k, s in S.items()}
    json.dump(dict(chamber='A (det3)', bundle=p.bundle, cache=p.cache, a=p.a, delay=p.delay, seeds=p.seeds,
                   t0='pinned at t0_abs[x][ftst], prior sigma 0.05 ns', fitter='wft.reco._fit_once (LM)',
                   arms=slim, paired=pairs), open(p.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
