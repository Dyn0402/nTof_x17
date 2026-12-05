#!/usr/bin/env python3
"""fine_timesync.py -- 1-s resolution clock offset between hv_monitor.csv and the n_TOF bunch log, per campaign,
chamber and day.  For each shift d, the matched-filter charge (template of the crate, no bootstrap) is fitted on every
usable sub-run with the pulse train moved by d, and the summed signal-to-noise sum(q)/sqrt(sum(var)) is recorded.  The
peak gives the offset.  Output: results/fine_timesync.csv, figures/fine_timesync.png"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import earlier_lib as L
import reduce_earlier as R

SH = np.arange(-120, 121, 1.0)


def q_only(t, i, PT, PV, w, shift):
    tt = np.round(t).astype(np.int64); t0, t1 = tt.min() - 10, tt.max() + 10
    grid = np.zeros(t1 - t0 + 1)
    a0, b0 = np.searchsorted(PT + shift, t0), np.searchsorted(PT + shift, t1)
    if b0 - a0 < 5: return np.nan, np.nan
    np.add.at(grid, np.ceil(PT[a0:b0] + shift).astype(np.int64) - t0, PV[a0:b0] / 100.0)
    Rr = sum(wk * grid[tt - t0 - k] for k, wk in zip(R.KLAGS, w))
    X = np.c_[np.ones(t.size), (t - t.mean()) / 3600.0, Rr]
    p, res, *_ = np.linalg.lstsq(X, i, rcond=None)
    s2 = np.sum((i - X @ p) ** 2) / max(t.size - 3, 1)
    try: v = s2 * np.linalg.inv(X.T @ X)[2, 2]
    except np.linalg.LinAlgError: return np.nan, np.nan
    return p[2], v


def main():
    a = pd.read_csv(os.path.join(L.RES, 'flash_charge_earlier_subruns.csv')).fillna({'flags': ''})
    a = a[(a.pulse_rate_hz > 0.05) & (a.n_pulses >= 30) & ~a['flags'].str.contains('beam_off|hv_ramp|hv_off|no_beam_log')]
    rows = []
    for camp in ('feb_beam', 'may_beam'):
        PT, PV, cov = L.load_pulses(camp)
        s = a[a.campaign == camp].copy(); s['day'] = s.date.str[:10]
        if camp == 'feb_beam': s = s[s.q_mf_per_1e12p_nc > 1]            # only sub-runs with a clear signal
        for (det, day), g in s.groupby(['det', 'day']):
            num = np.zeros(SH.size); den = np.zeros(SH.size)
            for _, r in g.iterrows():
                d = L.read_hv(f'{L.HVROOT}/{camp}/{r.run}/{r.subrun}/hv_monitor.csv')
                rc = L.det_channels(L.run_config(camp, r.run))[det][0]
                m = np.isfinite(d[rc + ' imon']) & (np.abs(d[rc + ' vmon'] - r.resist_v) < 1)
                if m.sum() < 60: continue
                w = R.TEMPLATE[R.crate_of(camp, rc)]
                for j, sh in enumerate(SH):
                    q, v = q_only(d['t'][m], d[rc + ' imon'][m], PT, PV, w, sh)
                    if np.isfinite(q) and v > 0: num[j] += q / v; den[j] += 1 / v
            if den.sum() == 0: continue
            snr = num / np.sqrt(den)
            j = int(np.nanargmax(snr))
            rows.append(dict(campaign=camp, det=det, day=day, n_subruns=len(g), best_shift_s=SH[j], snr_best=snr[j],
                             snr_at_0=snr[SH == 0][0], snr_rms_offpeak=float(np.std(snr[np.abs(SH - SH[j]) > 10]))))
            print(rows[-1], flush=True)
            rows[-1]['curve'] = snr
    df = pd.DataFrame(rows)
    df.drop(columns='curve').to_csv(os.path.join(L.RES, 'fine_timesync.csv'), index=False)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    for ax, (camp, det) in zip(axs, [('feb_beam', 'mx17_1'), ('may_beam', 'mx17_3'), ('may_beam', 'mx17_4')]):
        for _, r in df[(df.campaign == camp) & (df.det == det)].iterrows():
            ax.plot(SH, r.curve, lw=.9, label=r.day[5:])
        ax.set_title(f'{camp} {det}', fontsize=9); ax.set_xlabel('shift added to bunch-log times [s]'); ax.grid(alpha=.3)
        ax.legend(fontsize=6, ncol=2)
    axs[0].set_ylabel('summed matched-filter S/N')
    fig.tight_layout(); fig.savefig(os.path.join(L.OUTFIG, 'fine_timesync.png'), dpi=120)


if __name__ == '__main__':
    main()
