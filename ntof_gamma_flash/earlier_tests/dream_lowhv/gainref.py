"""gainref.py -- an independent reference for the per-strip gain: single deposits after the flash.

The flash profile (flashprofile.py) is gain x illumination. To separate them we use the post-flash
deposits (t > 3 us, hits.py definition, amplitude - baseline > 150 ADC, below 3000) of the same sub-runs,
summed over the non-railing voltages of a configuration. Per 25 mm bin we compare
  - the flash charge (V_hi - V_lo, flashprofile),
  - the late-deposit median amplitude: it scales with the local gain and does not depend on how many
    deposits there are,
  - the late-deposit count per live channel: it scales with the local illumination (and weakly with the
    gain, through the threshold).
If the flash structure follows the median amplitude, it is gain; if it follows the count with a flat
median, it is illumination (or a per-strip collection effect that also affects single deposits' rate).

    ../../../.venv/bin/python gainref.py
Outputs: results/gainref.csv, out/gainref.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import flashprofile as pf  # noqa: E402
import lh_io as io  # noqa: E402
import reduce as rd  # noqa: E402
import scan  # noqa: E402
from configs import CONF, sub as subname  # noqa: E402

KEYS = ['al6_carbon_20', 'cf6_carbon_20', 'al30_carbon_20', 'cf6_b4c_20']
S_MIN = 150


def main():
    rows = []
    fig, axs = plt.subplots(len(KEYS), 2, figsize=(14, 3.2 * len(KEYS)))
    for i, key in enumerate(KEYS):
        cfg = CONF[key]
        o, df = pf.config_profile(key, cfg)
        Vs = [V for V in pf.volts(cfg['run'], cfg['drift_V']) if V <= o['Vh']]
        pos = io.strip_positions('feb', cfg['run'])
        for j, feu in enumerate((4, 5)):
            x, fl, fle = pf.binned(df, feu, 'q_diff_fC')
            live = df[df.feu == feu].set_index('channel').live.to_numpy()
            A, B = [], []
            for V in Vs:
                d = rd.load('feb', cfg['run'], subname(V, cfg['drift_V']), feu)
                a = d['hit_a'] - d['hit_base']
                m = (d['hit_s'] >= S_MIN) & (a > 150) & (d['hit_a'] < 3000) & live[d['hit_ch']]
                A.append(a[m] / np.median(a[m]))
                B.append(np.floor(pos[feu][2][d['hit_ch'][m]] / pf.BIN).astype(int).clip(0, pf.NB - 1))
            A, B = np.concatenate(A), np.concatenate(B)
            nlive = np.array([live[np.floor(pos[feu][2] / pf.BIN).astype(int).clip(0, pf.NB - 1) == k].sum()
                              for k in range(pf.NB)])
            n = np.array([(B == k).sum() for k in range(pf.NB)])
            med = np.array([np.median(A[B == k]) if n[k] >= 40 else np.nan for k in range(pf.NB)])
            mede = np.array([1.2533 * A[B == k].std() / np.sqrt(n[k]) if n[k] >= 40 else np.nan for k in range(pf.NB)])
            cnt = np.where(nlive > 8, n / np.maximum(nlive, 1), np.nan)
            med, mede = med / np.nanmean(med), mede / np.nanmean(med)
            cnte = np.sqrt(np.maximum(n, 1)) / np.maximum(nlive, 1) / np.nanmean(cnt)
            cnt = cnt / np.nanmean(cnt)
            ok = np.isfinite(fl) & np.isfinite(med) & np.isfinite(cnt)
            r_med = float(np.corrcoef(fl[ok], med[ok])[0, 1])
            r_cnt = float(np.corrcoef(fl[ok], cnt[ok])[0, 1])
            rows.append(dict(key=key, feu=feu, n_hits=int(len(A)), rms_flash=float(np.nanstd(fl[ok])),
                             rms_median_amp=float(np.nanstd(med[ok])), median_amp_stat=float(np.nanmean(mede[ok])),
                             rms_count=float(np.nanstd(cnt[ok])), corr_flash_median=r_med, corr_flash_count=r_cnt))
            ax = axs[i, j]
            ax.errorbar(x, fl, fle, marker='o', ms=3, label='flash charge (V_hi - V_lo)')
            ax.errorbar(x + 2, med, mede, marker='s', ms=3, label=f'late-deposit median amplitude (r = {r_med:.2f})')
            ax.errorbar(x + 4, cnt, cnte, marker='^', ms=3, label=f'late-deposit count per strip (r = {r_cnt:.2f})')
            ax.axhline(1, color='k', lw=.5)
            ax.set_ylim(0.3, 1.8)
            ax.grid(alpha=.3)
            ax.legend(fontsize=7)
            ax.set_title(f'{key} ({cfg["run"]}), FEU {feu}: {len(A)} deposits', fontsize=9)
            ax.set_xlabel('s4 [mm] (vertical, + = up)' if feu == 4 else 's5 [mm] (horizontal)')
            ax.set_ylabel('relative to mean')
    plt.tight_layout()
    plt.savefig(os.path.join(io.out_root(), 'gainref.png'), dpi=80)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(io.results_dir(), 'gainref.csv'), index=False, float_format='%.4g')
    pd.set_option('display.width', 200)
    print(R.round(3).to_string())


if __name__ == '__main__':
    main()
