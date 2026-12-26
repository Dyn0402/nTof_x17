#!/usr/bin/env python3
"""gain_model.py --cache DIR --bundle E_bundle --out model.json: the spread constants of the forward model against the gain (run 66).

For each voltage the production fit (wft.reco._fit_once, t0 free, suppressed samples fitted as zeros, D_p of the beam gas 0.005) is
repeated on the same planes for a grid of sigma0 (X and Y) and of D_RC (Y, sigma0 = 0.30).  The best value is the minimum of a
parabola through the summed chi2.  Every voltage uses the same number of planes in each bin of the leading strip's peak, so that all
voltages have the same amplitude spectrum.  Errors: bootstrap over the planes."""
import argparse, glob, json, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..')); sys.path[:0] = [REPO, HERE]
from gain_sharing import prof, DEAD, CMBAD
BINS = [(450, 700), (700, 1100), (1100, 1800)]
S0 = (.22, .30, .38); RC = (1.4e-4, 2.2e-4, 3.0e-4)


def _init(bundle):
    from wft.calib import CalibrationBundle
    from wft import model as wm
    cal = CalibrationBundle.load(bundle)
    cal.dead, cal.hot, cal.t0_abs, cal.t0_prior_sigma, cal.bow, cal.v_map, cal.w0 = {}, {}, {}, 0.0, {}, {}, {}
    for k in [k for k in cal.hyper if k.startswith('sigma_p0_prof')]:
        cal.hyper[k] = []
    wm.ZS_CENSOR = False; wm.use_calibration(cal); wm.set_depth_bins(60); wm.set_nsamp(32)


def one(t):
    from wft import model as wm, reco as wr
    v, P = t; out = []
    grid = [(s, 2.2e-4) for s in S0] + ([(.30, r) for r in RC if r != 2.2e-4] if v == 'y' else [])
    for s, r in grid:
        hy = dict(wm.HYPER); hy.update(sigma_p0=s, sigma_p0_x=s, sigma_p0_y=s, Dp=.005, rc_D_y=r, rc_D_x=0.0)
        try:
            f = wr._fit_once(P, v, hy, None); out.append(float(f['chi2']) / max(int(f['dof']), 1))
        except Exception:
            return None
    return out if np.isfinite(out).all() else None


def best(g, C):
    m = C.mean(0); i = int(np.clip(np.argmin(m), 1, len(g) - 2)); p = np.polyfit(np.array(g[i - 1:i + 2]) - g[i], m[i - 1:i + 2], 2)
    return float(g[i] - p[1] / (2 * p[0]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cache', required=True); ap.add_argument('--bundle', required=True)
    ap.add_argument('--out', default=os.path.join(HERE, 'model.json')); ap.add_argument('--per-bin', type=int, default=400); ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--only', default='r???')
    a = ap.parse_args(); R = {}; rng = np.random.default_rng(3)
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.bundle,)) as pool:
        for f in sorted(glob.glob(os.path.join(a.cache, a.only + '.pkl')), reverse=True):
            L = os.path.basename(f)[:-4]; D = pickle.load(open(f, 'rb')); R[L] = {}
            for v in 'xy':
                base = set(DEAD[v]['dead']) | CMBAD | set(D['hot']); n = [0] * len(BINS); T = []
                for k in rng.permutation(sorted(D['events'])):
                    e = D['events'][int(k)]; bad = base | set(e['censor'][v]); p = prof(e[v], bad)
                    b = next((i for i, (lo, hi) in enumerate(BINS) if p and lo <= p[0] < hi), None)
                    if b is None or n[b] >= a.per_bin or np.isin(e[v]['ch'], list(bad)).any():
                        continue
                    n[b] += 1; T.append((v, {q: np.asarray(x, float) if q != 'ch' else np.asarray(x) for q, x in e[v].items()}))
                    if min(n) >= a.per_bin:
                        break
                C = np.array([c for c in pool.map(one, T, chunksize=8) if c is not None]); B = rng.integers(0, len(C), (300, len(C)))
                o = dict(n=len(C), per_bin=n, chi2dof=C.mean(0).tolist(), sigma0=best(S0, C[:, :3]), sigma0_err=float(np.std([best(S0, C[b, :3]) for b in B])))
                if v == 'y':
                    o.update(D_RC=best(RC, C[:, [3, 1, 4]]), D_RC_err=float(np.std([best(RC, C[b][:, [3, 1, 4]]) for b in B])))
                R[L][v] = o; print(L, v, {k: x for k, x in o.items()}, flush=True)
            json.dump(R, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
