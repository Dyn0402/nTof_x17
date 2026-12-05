#!/usr/bin/env python
"""s06_run223049.py -- the HV scan of run 223049 (DREAM run_131, 2026-02-28 15:02-16:34; carbon frame,
B4C 2.5 mm, He/C2H6 96.5/3.5, 6 mm gap, ~20 cm from the target), MGAS_2 only, 10-25 us of the n_TOF window.

Per HV plateau (resist, drift) and bunch class (D = dedicated, P = parasitic): number of bunches, mean pulse,
fraction of bunches that reach the ADC rail, mean charge (counts.ns and pC into 50 ohm), onset time, 50 % time,
cumulative charge fractions after the onset, and the pulse charge of the low-HV plateaus (null = pickup).
A 60 s settling cut is applied after every setpoint change. Writes results/run223049_plateaus.csv and
figures fig/r223049_*.png."""
import sys, os, json, numpy as np, pandas as pd
from scipy.ndimage import uniform_filter1d
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE, FIG, RES, MV_PER_COUNT

T0 = 10000                 # first sample of the TH1F, ns in the n_TOF window
RAIL = -32768
SETTLE_S = 60


def onset(m, noise, i_lo, nsig=3.0):
    """First sample of the last run above nsig*noise before the 30 % crossing (as in July t01)."""
    ms = uniform_filter1d(m, 5)
    i30 = i_lo + np.where(ms[i_lo:] > 0.3 * ms[i_lo:].max())[0][0]
    above = ms[:i30] > nsig * noise
    j = i30 - 1
    while j > i_lo and above[j]:
        j -= 1
    return j + 1, i30


def main():
    d = np.load(f'{BASE}/cache/run223049.npz', allow_pickle=True)
    x = d['wf'][:, :-1].astype(np.float64)
    b = np.median(x[:, :1500], 1); y = b[:, None] - x
    sat = (x <= RAIL + 1).any(1)
    cls = d['cls']; res = np.round(d['resist'] / 10) * 10; dr = np.round(d['drift'] / 100) * 100
    ok = (d['tsince'] > SETTLE_S) & np.isfinite(d['resist'])
    t = np.arange(x.shape[1]) + T0
    fc = MV_PER_COUNT[2] * 1e-3 / 50 * 1e-9 * 1e12   # pC per count.ns into 50 ohm
    # pickup (null): mean over all bunches at resist <= 510 V, drift 1000 V
    null = ok & (res <= 510) & (dr == 1000)
    m_null = y[null].mean(0)
    rows = []
    plats = sorted({(r, dd) for r, dd in zip(res[ok], dr[ok])}, key=lambda z: (-z[1], -z[0]))
    fig, axs = plt.subplots(2, 1, figsize=(11, 9))
    for (r, dd) in plats:
        for c in ('D', 'P'):
            s = ok & (res == r) & (dr == dd) & (cls == c)
            if s.sum() < 3:
                continue
            m = y[s].mean(0); noise = y[s][:, :1500].mean(0).std() + 1e-9
            q_win = y[s][:, 1500:6000].sum(1)          # 11.5-16 us
            row = dict(resist=r, drift=dd, cls=c, n=int(s.sum()), frac_saturated=float(sat[s].mean()),
                       q_mean_pC=float(q_win.mean() * fc), q_median_pC=float(np.median(q_win) * fc),
                       q_mean_minus_null_pC=float((q_win.mean() - m_null[1500:6000].sum()) * fc),
                       peak_mean_mV=float(m.max() * MV_PER_COUNT[2]))
            if m.max() > 10 * np.abs(m_null).max() and m.max() > 20 * noise:
                i0, i30 = onset(m, noise, 1200)
                cq = np.cumsum(np.clip(m[i0 - 20:6000], 0, None)); cq /= cq[-1]
                tt = np.arange(len(cq)) - 20
                bx = uniform_filter1d(m, 50)
                plateau = bx[i0:i0 + 500].max(); i50 = i0 + np.where(m[i0:] > 0.5 * plateau)[0][0]
                row.update(onset_to_half_early_plateau_ns=float(i50 - i0), t_peak_after_onset_ns=float(np.argmax(uniform_filter1d(m, 20)) - i0))
                row.update(onset_ns=float(t[i0]), t30_ns=float(t[i30]), t50_cum_ns=float(tt[np.searchsorted(cq, .5)]),
                           t10_cum_ns=float(tt[np.searchsorted(cq, .1)]), t90_cum_ns=float(tt[np.searchsorted(cq, .9)]),
                           f_0_40=float(np.interp(40, tt, cq)), f_40_400=float(np.interp(400, tt, cq) - np.interp(40, tt, cq)),
                           f_gt400=float(1 - np.interp(400, tt, cq)))
                if c == 'D':
                    lab = f'{int(r)}/{int(dd)} V'
                    axs[0].plot(t, m * MV_PER_COUNT[2], lw=.8, label=lab)
                    axs[1].plot(t - t[i0], m / m.max(), lw=.8, label=lab)
            rows.append(row)
    axs[0].plot(t, m_null * MV_PER_COUNT[2], 'k', lw=1, label='null (resist <= 510 V)')
    axs[0].set_xlim(11400, 14500); axs[0].set_ylabel('mean pulse (mV, positive = negative-going)'); axs[0].legend(fontsize=7)
    axs[0].set_xlabel('ns in the n_TOF window'); axs[0].set_title('Run 223049 MGAS_2, dedicated bunches')
    axs[1].set_xlim(-200, 2500); axs[1].set_xlabel('ns after the onset of the mean pulse'); axs[1].set_ylabel('normalised')
    axs[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f'{FIG}/r223049_mean_pulses.png', dpi=90)
    df = pd.DataFrame(rows); df.to_csv(f'{RES}/run223049_plateaus.csv', index=False)
    pd.set_option('display.width', 250); print(df.round(3).to_string())
    np.savez(f'{RES}/run223049_null.npz', t=t, m_null_counts=m_null)
    print('null: min/max mV', m_null.min() * MV_PER_COUNT[2], m_null.max() * MV_PER_COUNT[2],
          'integral 11.5-16us pC', m_null[1500:6000].sum() * fc)


if __name__ == '__main__':
    main()
