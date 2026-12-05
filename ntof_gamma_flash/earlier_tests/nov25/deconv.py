#!/usr/bin/env python
"""deconv.py -- Q3: arrival-time profile of the flash charge, by deconvolving the mean flash pulse with the
measured single-deposit pulse.

    ../../../.venv/bin/python deconv.py

Runs used: only runs after the 30 Nov access, when the MMs were mounted vertically and grounded (the earlier runs
14-33 carry a beam-synchronous ringing of +-20-30 % of the pulse on the mean waveform, see out/timeprofile/).
  76 ns peaking: 36, 37, 39 (none), 49, 51, 53, 55 (HV scan B), 58, 59 (none), 62 (3He/Al), 63 (Pb), 64 (Au),
                 69, 72 (Al+C);  kernel = singles of runs 58+63+72 (results/singles_<run>.npz)
  180 ns peaking: 80, 81, 84;  kernel = singles of run 84
Groups: strip_x, strip_y (resistive strips). The plein board is not deconvolved: its single pulse depends on the
lateral charge spread in the continuous resistive layer and is not well measured (few isolated pulses).

Method. The mean flash pulse of unrailed channel-events (timeprofile.run_profile) is fitted on [-150, 1500] ns
around its 2 % edge by non-negative least squares as sum_j a_j s(t - tau_j), with tau_j on a 10 ns grid from
-100 to 1200 ns (a first version with a 2.4 us grid put 20-35 % of the weight in a low, flat tail at 1-2.4 us
and was unstable at the early edge; the slow tail is quoted separately from the mean pulse itself, tail_*) and s the measured single-deposit pulse (aligned on its 50 % edge, peak 1). The a_j are the
arrival-time profile of the charge (in units of single-pulse peak; proportional to charge because all single
pulses have the same shape). We report times on the cumulative distribution: t05, t50, t90 relative to t02 (the
2 % point of the cumulative), and the fraction of the charge in the first 40 ns and in the first 100 ns after t02,
and the fraction after 500 ns and 1 us. The kernel's own time offset (50 % edge vs first charge) cancels in these
relative times. The 10 ns grid is finer than the 20 ns sampling, so neighbouring a_j are not independent; we
quote only cumulative quantities.
Writes results/deconv.csv and out/deconv/deconv_<run>.png, out/deconv/overview.png.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import nnls  # noqa: E402

import nov_io as io  # noqa: E402
from timeprofile import run_profile  # noqa: E402

RUNS76 = [36, 37, 39, 49, 51, 53, 55, 58, 59, 62, 63, 64, 69, 72]
RUNS180 = [80, 81, 84]
LABEL = {36: 'none', 37: 'none', 39: 'none', 49: 'HV 500/470', 51: 'HV 490/460', 53: 'HV 480/450',
         55: 'HV 470/440', 58: 'none', 59: 'none', 62: '3He/Al', 63: 'Pb', 64: 'Au', 69: 'Al+C', 72: 'Al+C',
         80: 'none 20cm', 81: 'none 20cm', 84: 'none 5cm'}


def kernel(runs, group):
    acc, n = 0, 0
    for r in runs:
        z = np.load(os.path.join(io.results_dir(), f'singles_{r}.npz'))
        if group in z:
            w = np.nan_to_num(z[group])
            k = int(z[group + '_n'])
            acc = acc + w * k
            n += k
            t = z['t']
    s = acc / n
    s = s / s.max()
    return t, s, n


def deconv(t, w, ts, s, grid=np.arange(-100, 1200, 10.0)):
    sel = (t >= -150) & (t <= 1500)
    tt = t[sel]
    A = np.array([np.interp(tt - tau, ts, s, left=0, right=0) for tau in grid]).T
    a, res = nnls(A, w[sel])
    model = A @ a
    return grid, a, tt, model, w[sel]


def cum_stats(grid, a):
    c = np.cumsum(a) / a.sum()
    def tq(q):
        return float(np.interp(q, c, grid))
    t02 = tq(0.02)
    out = dict(t02=t02, t05=tq(0.05) - t02, t50=tq(0.5) - t02, t90=tq(0.9) - t02)
    for d in (40, 100, 200):
        out[f'f_first{d}ns'] = float(np.interp(t02 + d, grid, c)) - 0.02
    out['f_after500'] = 1 - float(np.interp(t02 + 500, grid, c))
    out['f_after1000'] = 1 - float(np.interp(t02 + 1000, grid, c))
    return out


def main():
    rows = []
    prof = {}
    for runs, kruns in ((RUNS76, [58, 63, 72]), (RUNS180, [84])):
        for r in runs:
            _, curves, _ = run_profile(r)
            for g in ('strip_x', 'strip_y'):
                if (g, 'unrailed') not in curves:
                    continue
                t, w = curves[(g, 'unrailed')]
                ts, s, nk = kernel(kruns, g)
                grid, a, tt, model, data = deconv(t, w, ts, s)
                st = cum_stats(grid, a)
                rms = np.sqrt(np.mean((model - data) ** 2))
                pos = np.clip(w, 0, None)
                m = (t >= -150) & (t <= 3000)
                tail = dict(tail_after1us=pos[m & (t > 1000)].sum() / pos[m].sum(),
                            tail_after500=pos[m & (t > 500)].sum() / pos[m].sum())
                ms = (ts >= -150) & (ts <= 2400)
                ps = np.clip(np.nan_to_num(s), 0, None)
                tail['single_after500'] = ps[ms & (ts > 500)].sum() / ps[ms].sum()
                rows.append(dict(run=r, label=LABEL[r], group=g, kernel_runs='+'.join(map(str, kruns)),
                                 kernel_n=nk, fit_rms=rms, **st, **tail))
                prof[(r, g)] = (grid - st['t02'], a / a.sum(), tt, model, data)
                fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
                ax[0].plot(tt, data, 'k', lw=1, label='mean flash pulse')
                ax[0].plot(tt, model, 'r--', lw=1, label='fit: arrivals x single pulse')
                ax[0].plot(ts, s * data.max() / 3, 'b:', lw=1, label='single deposit (scaled)')
                ax[0].set_xlim(-200, 2000)
                ax[0].legend(fontsize=7)
                ax[0].set_xlabel('time after 2 % edge (ns)')
                ax[1].step(grid - st['t02'], np.cumsum(a) / a.sum(), where='post')
                ax[1].set_xlim(-100, 1500)
                ax[1].set_xlabel('arrival time after the first 2 % of the charge (ns)')
                ax[1].set_ylabel('cumulative fraction of charge')
                ax[1].set_title(f'run {r} {LABEL[r]} {g}: t50 {st["t50"]:.0f} ns, t90 {st["t90"]:.0f} ns', fontsize=8)
                fig.tight_layout()
                fig.savefig(os.path.join(io.out_dir('deconv'), f'deconv_{r}_{g}.png'), dpi=100)
                plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(io.results_dir(), 'deconv.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(df.round(3).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, g in enumerate(('strip_x', 'strip_y')):
        for r in (58, 63, 72, 53, 49, 84, 80):
            if (r, g) in prof:
                gr, a, *_ = prof[(r, g)]
                ax[i].plot(gr, np.cumsum(a), label=f'{r} {LABEL[r]}')
        ax[i].set_xlim(-50, 1200)
        ax[i].set_xlabel('arrival time after the first 2 % of the charge (ns)')
        ax[i].set_ylabel('cumulative fraction')
        ax[i].set_title(g)
        ax[i].legend(fontsize=7)
        ax[i].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(io.out_dir('deconv'), 'overview.png'), dpi=120)


if __name__ == '__main__':
    main()
