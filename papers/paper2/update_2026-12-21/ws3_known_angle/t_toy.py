#!/usr/bin/env python3
"""t_toy.py -- which column-duration estimator recovers the true duration when the column loses charge along the drift?

Noise-free toy with chamber E's pass template (tmpl_x).  A head-on column of true duration T_true: the charge per unit
drift time falls as exp(-u / tau) (attachment; q_end/q_start = exp(-T/tau)), each slice lands with the footprint
sigma(u)^2 = sigma0^2 + 2 Dd u on 9 strips (x_width.predict_x with per-slice weights), the strip sum is sampled every
60 ns at a random phase, and the per-sample median of the peak-normalised sums over 200 phases is the 'beam-style'
stack; the aligned stack is x_width's own (rc_diffusion.stack on the same events).  Then each estimator:
  x_width    (uniform charge, free sigma0, Dd, T)       -- the bench estimator
  box        (linear charge gradient, boxfit)          -- vbox / zsstack
  flat       (uniform box, boxfit)
on the beam-like case (T 2200 ns, Dp 0.017, 64 samples) and the bench-like case (T 930 ns, Dp 0.021, 32 samples),
for q_end/q_start = 1.0, 0.63 (CF4 extent attachment, rerun/det4_gap), 0.45 and 0.3.
Writes results_t_toy.json (this folder).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t_estimators as TE                      # noqa: E402  (paths, boxfit, x_width, rc_diffusion)
import x_width as xw                           # noqa: E402
import s4_stacks                               # noqa: E402
from rc_diffusion import STEP, OFFS, F         # noqa: E402

SAMPLE = 60.0


def column(h, T, tau, sig0, Dd, n_fine):
    """(9, n_fine) per-strip signal on a STEP (30 ns) grid starting at the column start; charge exp(-u/tau)."""
    nf = T / STEP; nu = int(np.ceil(nf)); w = np.ones(nu); w[-1] = nf - (nu - 1)
    u = (np.arange(nu) + 0.5) * STEP
    w = w * (np.exp(-u / tau) if np.isfinite(tau) else 1.0)
    Fo = np.array([F(np.sqrt(sig0 ** 2 + 2 * Dd * u), o) for o in OFFS]) * w
    H = np.zeros((nu, n_fine))
    for k in range(nu):
        m = min(len(h), n_fine - k)
        if m > 0:
            H[k, k:k + m] = h[:m]
    return Fo @ H


def events(h, T, tau, sig0, Dd, nsamp, t_start, n=200, amp=2000.0, seed=1):
    rng = np.random.default_rng(seed)
    n_fine = int(nsamp * SAMPLE / STEP) + 200
    P = column(h, T, tau, sig0, Dd, n_fine)
    P = amp * P / P.sum(0).max()
    tf = np.arange(n_fine) * STEP
    ev = {}
    for i in range(n):
        ph = rng.uniform(0, SAMPLE)
        ts = np.arange(nsamp) * SAMPLE - t_start - ph          # time since the column start at each sample
        W = np.array([np.interp(ts, tf, p, left=0.0, right=0.0) for p in P])
        ev[i] = dict(tan_x=0.0, x=dict(ch=np.arange(9), pos=np.arange(9) * 0.78, W=W))
    return ev


def main():
    bdir = os.path.join(TE.WD, 'bundle')
    h = s4_stacks.pass_template(bdir)
    z = np.load(os.path.join(bdir, 'arrays.npz'))
    tg, tm = np.asarray(z['grid'], float), np.asarray(z['tmpl_x'], float); tm = tm / tm.max()
    cases = {'beam': dict(T=2200.0, Dd=0.017 ** 2 / 2, sig0=0.30, nsamp=64, t_start=700.0,
                          rn=((200, 1000), (1200, 3400)), rg=((-500, 300), (1200, 3400))),
             'bench': dict(T=930.0, Dd=0.021 ** 2 / 2, sig0=0.40, nsamp=32, t_start=200.0,
                           rn=((-300, 700), (400, 1800)), rg=((-500, 300), (400, 1800)))}
    out = {}
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as pool:
        for name, c in cases.items():
            for qend in (1.0, 0.63, 0.45, 0.30):
                tau = np.inf if qend == 1.0 else -c['T'] / np.log(qend)
                ev = events(h, c['T'], tau, c['sig0'], c['Dd'], c['nsamp'], c['t_start'])
                m = xw.measure(pool, h, ev, c['T'], 0)
                kn = TE.kern_on(np.arange(c['nsamp']) * SAMPLE, tg, tm); kg = TE.kern_on(TE.GRID, tg, tm)
                b = TE.all_box(list(ev.values()), ev, 'x', c['nsamp'], kn, kg, c['rn'], c['rg'])
                r = dict(T_true=c['T'], q_end=qend, xwidth=m['T'], **b)
                r.update({f'{k}_over_true': v / c['T'] for k, v in list(r.items()) if k not in ('T_true', 'q_end')})
                out[f'{name}_qend{qend}'] = r
                print(name, qend, {k: round(v, 3) for k, v in r.items() if k.endswith('over_true')}, flush=True)
    json.dump(out, open(os.path.join(HERE, 'results_t_toy.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
