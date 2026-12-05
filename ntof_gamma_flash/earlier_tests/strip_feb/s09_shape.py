#!/usr/bin/env python
"""s09_shape.py -- arrival-time fractions of the flash charge on the strips (runs 223009+223011, MGAS1/MGAS4)
and comparison with run 223049 (MGAS_2, 540-550 V).

Inputs: results/flash_223009_223011.npz (mean M and Poisson variance V per channel and class, from s07),
the per-bunch traces (for the 10th-percentile 'floor' that is present in every bunch), and the drift time
of results/magboltz_heeth.json.

For each channel and class:
  t0       onset of the mean pulse: first sample of the last run above 3 sigma (5-ns smoothed) before the
           30 % crossing, as in the July study.
  AC       the channels are AC coupled; the mean is restored with a first-order inverse high-pass
           x = y + (1/tau) * cumsum(y), for tau = 0.8, 1.5 and 4 us (range of the isolated-pulse undershoot
           and of the flash undershoot), and the fractions are quoted for each tau.
  fractions of the restored positive charge in [t0, t0+40], [t0+40, t0+400], [t0+400, t0+1500],
           [t0+1500, t0+15000] ns, for
           (a) the full mean,
           (b) the mean minus the 'floor' (the 10th percentile over bunches, in the first 200 ns after t0 only):
               the part of the early pulse that is the same in every bunch (pickup or very many small deposits),
           (c) the Poisson variance V(t) (deposit-weighted, q^2), blind to anything that repeats every bunch.
Writes results/shape_fractions.json, results/shape_fractions.csv and fig/shape_*.png."""
import sys, os, json, numpy as np, pandas as pd
from scipy.ndimage import uniform_filter1d
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIG, RES, MV_PER_COUNT
from s07_raw_flash import load_aligned, WIN, CLASSES

WINS = [(0, 40), (40, 400), (400, 1500), (1500, 13000)]
TAUS = [800., 1500., 4000.]


def onset(m, noise, lo, nsig=3.0):
    ms = uniform_filter1d(m, 5)
    i30 = lo + np.where(ms[lo:] > 0.3 * ms[lo:].max())[0][0]
    j = i30 - 1
    while j > lo and ms[j] > nsig * noise:
        j -= 1
    return j + 1, i30


def restore(y, tau, i_start):
    z = y.copy(); z[:i_start] = 0
    return z + np.cumsum(z) / tau


def fractions(x, i0, wins=WINS):
    tot = x[i0:i0 + wins[-1][1]].sum()
    return [float(x[i0 + a:i0 + b].sum() / tot) for a, b in wins], float(tot)


def main():
    Y, CL, M = load_aligned([223009, 223011], chans=(1, 4))
    t = np.arange(*WIN)
    F = np.load(f'{RES}/flash_223009_223011.npz')
    rows = []
    for c in (1, 4):
        fig, axs = plt.subplots(3, 1, figsize=(11, 11))
        for cl, users in CLASSES.items():
            s = np.isin(M['user'], users) & ~CL[c]
            m = F[f'M{c}_{cl}'].astype(float); v = F[f'V{c}_{cl}'].astype(float)
            noise = m[:1000].std()
            i0, i30 = onset(m, noise, 1000)
            floor = np.percentile(Y[c][s], 10, axis=0).astype(float)
            fl = np.zeros_like(m); fl[i0:i0 + 200] = np.clip(floor[i0:i0 + 200], 0, None)
            for tau in TAUS:
                for lab, x in (('mean', restore(m, tau, i0 - 50)), ('mean_minus_floor', restore(m - fl, tau, i0 - 50))):
                    fr, tot = fractions(np.clip(x, 0, None), i0)
                    rows.append(dict(ch=f'MGAS{c}', cls=cl, n=int(s.sum()), tau_ns=tau, estimator=lab, t0_ns=float(t[i0]),
                                     f_0_40=fr[0], f_40_400=fr[1], f_400_1500=fr[2], f_1500_13000=fr[3]))
            vv = np.clip(uniform_filter1d(v, 5), 0, None)
            fr, _ = fractions(vv, i0)
            rows.append(dict(ch=f'MGAS{c}', cls=cl, n=int(s.sum()), tau_ns=np.nan, estimator='poisson_variance', t0_ns=float(t[i0]),
                             f_0_40=fr[0], f_40_400=fr[1], f_400_1500=fr[2], f_1500_13000=fr[3]))
            # floor share of the early pulse
            rows[-1]['floor_share_of_mean_0_200'] = float(fl[i0:i0 + 200].sum() / max(m[i0:i0 + 200].sum(), 1e-9))
            k = list(CLASSES).index(cl)
            axs[0].plot(t, m * MV_PER_COUNT[c], f'C{k}', lw=.8, label=f'{cl} mean ({s.sum()})')
            axs[0].plot(t, floor * MV_PER_COUNT[c], f'C{k}', lw=.6, ls=':', label=f'{cl} 10th percentile')
            x = restore(m, 1500., i0 - 50)
            axs[1].plot(t - t[i0], x / x[i0:i0 + 3000].max(), f'C{k}', lw=.8, label=f'{cl} restored, tau 1.5 us')
            axs[2].plot(t - t[i0], vv / vv[i0:i0 + 3000].max(), f'C{k}', lw=.8, label=f'{cl} Poisson variance')
        axs[0].set_xlim(-1850, 0); axs[0].set_xlabel('ns after PKUP peak'); axs[0].set_ylabel('mV'); axs[0].legend(fontsize=7)
        axs[0].set_title(f'MGAS{c}, runs 223009 + 223011, 520/1000 V')
        for ax in axs[1:]:
            ax.set_xlim(-100, 2000); ax.set_xlabel('ns after the onset t0 of the mean pulse'); ax.legend(fontsize=7)
            ax.axhline(0, color='gray', lw=.5)
            for a in (40, 400): ax.axvline(a, color='gray', ls=':', lw=.6)
        plt.tight_layout(); plt.savefig(f'{FIG}/shape_MGAS{c}.png', dpi=90); plt.close()
    df = pd.DataFrame(rows)
    df.to_csv(f'{RES}/shape_fractions.csv', index=False)
    pd.set_option('display.width', 250); print(df.round(3).to_string())


if __name__ == '__main__':
    main()
