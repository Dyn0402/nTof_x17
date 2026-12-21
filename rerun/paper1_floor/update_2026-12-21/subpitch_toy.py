#!/usr/bin/env python3
"""subpitch_toy.py DET N [JOBS] -- is the sub-pitch dependence of the X angle spread (chamber A, map angles) the imaging footprint?

The floor toy (rerun/model_audit/ws_floor/floor_toy.py: ionisation, drift, Polya gain, pulse, noise, saturation), X view, with the
track's landing offset uniform over one strip pitch.  Only the footprint of each electron's charge on the X strips changes:
  gauss      a Gaussian of sigma0 = 0.30 mm (the production model; generation = fit): the control
  img<u>     the as-built imaging response of the resistive strips (486 um on the 780 um pitch, W2 boundary, 53 um insulator,
             4 MOhm/sq, ions f_ion 0.908 / 340 ns, CR-RC^2 180 ns, same-time fractions at the centre channel's shaped peak):
             papers/paper2/hits_daq/results/coupling_imaging_kernel.json, kernel greens_comb_w2_p780_u+<u>_rho4M, arm
             'x|ions|funnel<f>|smear0' (smear 0: the toy diffuses each electron itself).  u = offset of the resistive strip
             centre from the X channel centre: 390 = as designed (strip over the channel border); 300 and 200 bracket the
             registration model's 340 -> 200 um across chamber A (rerun/paper1_gap/xasym_registration).
The fit is always the production-type Gaussian model with sigma0 = 0.30 mm (floor_toy.fit_event, started at the truth), so the
imaging arms measure what a Gaussian-footprint fit makes of an imaging footprint.
Track angles: the chamber's bench ig sample, |tan_ref_x| < 0.15 (the data test's cut).
Output: $WORK_DATA/paper2_update/ws2/toy/subpitch_<DET>.npz: per config rows (tan, xoff_true, p0_fit, dtheta_deg).
"""
import json
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(REPO, 'rerun', 'model_audit', 'ws_floor')]
import floor_toy as F  # noqa: E402

F.AUDIT = '/media/ucla/work/paper2_hits/bundles'
WD = os.environ.get('WORK_DATA', '/media/ucla/work')
OUT = os.path.join(WD, 'paper2_update', 'ws2', 'toy')
FRAMES = os.environ.get('FLOOR_FRAMES', os.path.join(WD, 'paper2_update', 'ws2', 'frames'))
KJSON = os.path.join(REPO, 'papers', 'paper2', 'hits_daq', 'results', 'coupling_imaging_kernel.json')
S0 = 0.30
ROWS = {'det3': ('sat_det3', 'c26__mx17_det3_p2_det1_overnight_6-27-26__long_run_p2_det1_sanity_check__mx17_3'),
        'det2': ('o22_long_det2', 'c26__mx17_det2_det3_overnight_6-22-26__long_run__mx17_2')}
CONFIGS = ('gauss', 'img390', 'img300', 'img200', 'img390f1', 'img300f1')


def tables():
    K = json.load(open(KJSON))['kernels']
    T = {}
    for c in CONFIGS:
        if not c.startswith('img'):
            continue
        u, fun = c[3:6], ('1' if c.endswith('f1') else '0')
        r = K[f'greens_comb_w2_p780_u+{u}_rho4M.npz']['views']['x'][f'x|ions|funnel{fun}|smear0']
        T[c] = tuple(np.asarray(r[k], float) for k in ('phase', 'near_peak', 'far_peak', 'far2_peak'))
    return T


TAB = tables()


def footprint_img(pos, xc, tab):
    """fraction of each electron's charge on each strip (pos, PITCH): the imaging response at the centre's peak."""
    ph_t, near_t, far_t, far2_t = tab
    k0 = np.round(xc / F.PITCH)
    ph = (xc - k0 * F.PITCH) / F.PITCH                        # [-0.5, 0.5], position relative to the nearest channel centre
    s = np.where(ph >= 0, 1.0, -1.0)
    w = {0: np.ones_like(ph), 1: np.interp(ph, ph_t, near_t), -1: np.interp(ph, ph_t, far_t), -2: np.interp(ph, ph_t, far2_t)}
    tot = sum(w.values())
    kk = np.round(pos / F.PITCH)
    A = np.zeros((len(pos), len(xc)))
    for m, wm in w.items():
        tgt = k0 + m * s
        A += (kk[:, None] == tgt[None, :]) * (wm / tot)[None, :]
    return A


def gen_event(tan, P, adc, tmpl, rng, cfg):
    g_t, h_t = tmpl
    z, x = F.electrons(tan, P, rng)
    xoff = rng.uniform(-F.PITCH / 2, F.PITCH / 2)
    xl, ul = F.drift(z, x + xoff, P, rng)
    gain = rng.gamma(1 + F.THETA, 1.0 / (1 + F.THETA), len(z))
    t0 = 300.0 + rng.uniform(0, F.DT_SAMP)
    xmax = P['G'] * tan
    pos = np.arange(np.floor((min(0, xmax) - 6 * F.PITCH) / F.PITCH), np.ceil((max(0, xmax) + 6 * F.PITCH) / F.PITCH) + 1) * F.PITCH
    ts = np.arange(F.NSAMP) * F.DT_SAMP
    Fp = F.footprint(pos, xl, S0) if cfg == 'gauss' else footprint_img(pos, xl, TAB[cfg])
    W = (Fp * (gain * adc)[None, :]) @ np.interp(ts[None, :] - (t0 + ul)[:, None], g_t, h_t, left=0, right=0)
    W = W + rng.normal(0, 1, W.shape) * P['noise']
    sat = W >= F.SAT
    return np.minimum(W, F.SAT), sat, pos, dict(tan=tan, p0=xoff, t0=t0)


def directions(det):
    t = []
    for k in ROWS[det]:
        f = pd.read_parquet(os.path.join(FRAMES, f'{k}.parquet'), columns=['view', 'tan_ref', 'ig'])
        t.append(f[(f.view == 'x') & f.ig].tan_ref.to_numpy())
    t = np.concatenate(t)
    return t[np.abs(t) < 0.15]


def job(a):
    det, cfg, n, seed, dirs = a
    P = F.params(det, 'full')
    P['s0'] = S0
    tmpl = F.load_template(det)
    adc = F.adc_scale(F.params(det, 'full'), np.random.default_rng(12345))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        tan = float(dirs[rng.integers(len(dirs))])
        W, sat, pos, tr = gen_event(tan, P, adc, tmpl, rng, cfg)
        par, c2, _ = F.fit_event(W, sat, pos, P, tmpl, tr)
        out.append((tan, tr['p0'], par[0], np.degrees(np.arctan(par[1]) - np.arctan(tan)), c2))
    return out


if __name__ == '__main__':
    from multiprocessing import Pool
    det, n = sys.argv[1], int(sys.argv[2])
    nj = int(sys.argv[3]) if len(sys.argv) > 3 else 14
    cfgs = sys.argv[4].split(',') if len(sys.argv) > 4 else CONFIGS
    dirs = directions(det)
    chunk = 50
    res = {}
    with Pool(nj) as pool:
        for ci, c in enumerate(cfgs):
            js = [(det, c, chunk, 50000 + i, dirs) for i in range(n // chunk)]      # same seeds: event-paired across configs
            res[c] = np.array([r for part in pool.map(job, js) for r in part], float)
            print(c, res[c].shape, flush=True)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f'subpitch_{det}.npz')
    if os.path.exists(p):
        old = dict(np.load(p))
        old.update(res)
        res = old
    np.savez(p, **res)
    print(p)
