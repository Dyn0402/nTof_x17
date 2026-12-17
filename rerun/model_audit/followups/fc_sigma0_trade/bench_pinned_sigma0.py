#!/usr/bin/env python3
"""bench_pinned_sigma0.py -- sigma0 on bench head-on planes with t0 PINNED at the measured trigger latency, the way the
bench pass reconstructs them (2026-12-17).

On the bench, t0 is fixed by the scintillator trigger (bundle t0_abs = C - 10 ns * ftst, ws_t0 F1), and the pass-1
bundles carry it.  The October bench head-on grids (fc_headon_grid.py --kind bench) left t0 free, and gave sigma0
0.19-0.27 mm.  Here, per head-on plane (|tan_M3| < TANMAX, the bench05 selection of fc_headon_grid.select_bench):
p0 and w from a fit with t0 pinned (prior sigma 0.05 ns, as in the pass), then chi2 on a grid of
sigma0 x Dp at t0 = pin + delta for delta in DELTAS.  The pass-1 bundle supplies everything else (templates, rc_D_y,
K, mask).  Output: per-plane chi2[delta, s0, dp] and the free-t0 LM fit for comparison.

    bench_pinned_sigma0.py --cache cache.pkl --bundle <pass-1 calib_bundle> --out o.pkl [--tanmax 0.05] [--nev 600]
"""
import argparse, json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fc_headon_grid as g                                            # noqa: E402

S0 = np.round(np.arange(0.10, 0.501, 0.02), 3)                        # 21
DP_REL = np.array([0.75, 0.85, 0.925, 1.0, 1.075, 1.15, 1.25])       # x the bundle's Dp
DELTAS = np.arange(-100.0, 101.0, 20.0)                               # t0 - pin [ns]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True); ap.add_argument('--bundle', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--tanmax', type=float, default=0.05); ap.add_argument('--nev', type=int, default=600)
    ap.add_argument('--pkmax', type=float, default=3500.0)
    a = ap.parse_args()
    g.PKMAX_BENCH = a.pkmax
    g._init(a.cache, a.bundle, 'bench', 0.0)
    from wft import model as wm
    cal, E = g._CAL, g._EV
    b = json.load(open(os.path.join(a.bundle, 'bundle.json')))
    dead = {p: list(b.get('dead', {}).get(p, [])) for p in 'xy'}
    dp0 = float(cal.hyper['Dp']); DP = np.round(dp0 * DP_REL, 5)

    def pin_of(e, v):
        ft = e.get(f'ftst_{v}')
        t = (cal.t0_abs or {}).get(v, {})
        if ft is None or int(ft) < 0 or not t:
            return None
        return float(t.get(str(int(ft)), t.get(int(ft), np.nan)))

    out = {}
    for v in 'xy':
        eids = [k for k in sorted(E) if g.select_bench(E[k], v, dead[v], a.tanmax) and pin_of(E[k], v) is not None
                and np.isfinite(pin_of(E[k], v))][:a.nev]
        rows = []
        for eid in eids:
            P = dict(E[eid][v]); P['W'] = np.asarray(P['W'], float)
            if P['W'].shape[1] != wm.NSAMP:
                wm.set_nsamp(P['W'].shape[1])
            pin = pin_of(E[eid], v); hy = dict(cal.hyper)
            p0i, _, t0i = wm.init_guess(P, v)
            try:
                rp = wm.fit_plane_raw(P, v, p0i, 0.0, pin, hyper=hy, t0_prior=(pin, 0.05))
                rf = wm.fit_plane_raw(P, v, p0i, 0.0, t0i, hyper=hy)
            except Exception:
                continue
            if not np.isfinite(rp['chi2']):
                continue
            Wp, noise, pos, sat = wm.prep_plane(P, v)
            G = np.full((len(DELTAS), len(S0), len(DP)), np.inf, np.float32)
            for m, d in enumerate(DELTAS):
                for i, s in enumerate(S0):
                    for j, dp in enumerate(DP):
                        h = dict(hy); h[f'sigma_p0_{v}'] = float(s); h['Dp'] = float(dp)
                        G[m, i, j] = wm.chi2_plane(v, Wp, noise, pos, sat, rp['p0'], rp['w'], pin + d, h, snap_t0=False)[0]
            rows.append(dict(eid=int(eid), G=G, pin=pin, dof=rp['dof'], chi2_pin=rp['chi2'], t0_free=rf['t0'],
                             chi2_free=rf['chi2'], tan=float(E[eid].get(f'tan_{v}', np.nan)), amax=float(P['W'].max())))
        out[v] = rows
        print(f'{v}: {len(rows)} planes', flush=True)
    pickle.dump(dict(S0=S0, DP=DP, DELTAS=DELTAS, dp_bundle=dp0, sigma0_bundle=float(cal.hyper.get(f'sigma_p0_x', np.nan)),
                     args=vars(a), rows=out), open(a.out, 'wb'), protocol=4)
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
