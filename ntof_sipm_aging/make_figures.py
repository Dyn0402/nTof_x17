#!/usr/bin/env python3
"""
make_figures.py -- the figures of the SiPM-wall ageing study, each with its CSV.

    python -m ntof_sipm_aging.make_figures

Reads ``OUT/ntof/*.csv``, ``OUT/mm/*.csv`` and ``OUT/trends/*.csv``; writes ``OUT/figures/``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sept26_prelim_analysis import figstyle as fs  # noqa: E402
from ntof_sipm_aging.common import ARMS, OUT, out_dir  # noqa: E402

FIG = out_dir('figures')
DRIFT = {('C', 2): 'C ch2', ('D', 7): 'D ch7'}
GREY = '#b8bec7'
DATEFMT = mdates.DateFormatter('%d %b')


def _dates(ax, every=4):
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=every))
    ax.xaxis.set_major_formatter(DATEFMT)


def ends_trend():
    """Per-end response (trigger-free bar coincidences, 1-10 ms) per day, relative to 17-18 July."""
    B = pd.read_csv(OUT / 'ntof' / 'bars_run.csv', parse_dates=['t'])
    B = B[(B.window == 'late') & B.t.notna()]
    rows = []
    for e in (1, 2):
        x = B.assign(ch=2 * B.g + e, y=B[f'ln_e{e}'])
        rows.append(x[['t', 'arm', 'ch', 'y']])
    L = pd.concat(rows)
    L['day'] = L.t.dt.floor('D')
    D = L.groupby(['arm', 'ch', 'day']).y.median().reset_index()
    ref = D[D.day < '2026-07-19'].groupby(['arm', 'ch']).y.median().rename('ref')
    D = D.join(ref, on=['arm', 'ch'])
    D['change_pct'] = 100 * (np.exp(D.y - D.ref) - 1)
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 6.0), sharex=True, sharey=True)
    for ax, arm in zip(axs.flat, ARMS):
        fs.strip(ax)
        x = D[D.arm == arm]
        for ch, y in x.groupby('ch'):
            hi = (arm, ch) in DRIFT
            ax.plot(y.day + pd.Timedelta('12h'), y.change_pct, '-' if hi else '-',
                    color=fs.DET_COLOR[arm] if hi else GREY, lw=2.2 if hi else 1.0, zorder=3 if hi else 2,
                    marker=fs.DET_MARKER[arm] if hi else None, ms=3.5)
            if hi:
                ax.annotate(DRIFT[(arm, ch)], (y.day.iloc[-1] + pd.Timedelta('12h'), y.change_pct.iloc[-1]),
                            xytext=(-4, -16), textcoords='offset points', ha='right', color=fs.DET_COLOR[arm],
                            fontsize=fs.BASE_PT * 0.9)
        ax.axhline(0, color=fs.LINE, lw=0.8)
        ax.set_title(f'Wall {arm}', loc='left', fontsize=fs.BASE_PT, color=fs.DET_COLOR[arm])
        _dates(ax)
    for ax in axs[:, 0]:
        ax.set_ylabel('response change (%)')
    axs[0, 0].set_ylim(-19, 6)
    fs.preliminary(axs[0, 1])
    fs.fig_title(fig, 'Two SiPMs lose ~15 % in 24 days; the other 30 move by 1-3 % together',
                 'Each line: one SiPM, median per day of its amplitude in end-to-end bar coincidences '
                 '1-10 ms after the flash (no trigger), relative to 17-18 July')
    return fs.save(fig, FIG / 'ends_trend', data=D)


def change_per_channel():
    b = pd.read_csv(OUT / 'trends' / 'bars_fits.csv')
    b = b[b.quantity.str.startswith('end')].copy()
    b['channel'] = b.channel.astype(int)
    m = pd.read_csv(OUT / 'trends' / 'mm_fits.csv')
    T = b.merge(m[['arm', 'channel', 'change_pct', 'err_pct_day', 'threshold_limited']].rename(
        columns={'change_pct': 'mm_change_14d', 'err_pct_day': 'mm_err_pct_day'}), on=['arm', 'channel'])
    T['bars_change_24d'] = T.change_pct
    T['bars_err'] = T.err_pct_day * T.span_days
    T['mm_err'] = T.mm_err_pct_day * 14
    T = T.sort_values(['arm', 'channel']).reset_index(drop=True)
    x = np.arange(len(T)) + np.repeat(np.arange(4) * 1.0, 8)
    fig, ax = fs.figure(figsize=(9.6, 3.8))
    for arm in ARMS:
        s = T.arm == arm
        ax.errorbar(x[s] - 0.17, T.bars_change_24d[s], yerr=T.bars_err[s], fmt='o', color=fs.DET_COLOR[arm],
                    ms=5, lw=1, label='trigger-free, 17 Jul-10 Aug' if arm == 'A' else None)
        mm = s & ~T.threshold_limited
        ax.errorbar(x[mm] + 0.17, T.mm_change_14d[mm], yerr=T.mm_err[mm], fmt='D', mfc='white', mew=1.3,
                    color=fs.DET_COLOR[arm], ms=4.5, lw=1, label='MM-tagged, 27 Jul-10 Aug' if arm == 'A' else None)
    ax.axhline(0, color=fs.LINE, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{a}{c}' for a, c in zip(T.arm, T.channel)], fontsize=fs.BASE_PT * 0.78)
    ax.set_ylabel('change over the period (%)')
    ax.legend(loc='lower left', ncol=2)
    fs.preliminary(ax)
    fs.title(ax, 'Change of each SiPM\'s response over the beam time',
             'MM-tagged points of wall D group 4 (D7, D8) are left out: that group sits on its trigger threshold')
    return fs.save(fig, FIG / 'change_per_channel', data=T)


def daynight():
    C = pd.read_csv(OUT / 'trends' / 'mm_common_series.csv', parse_dates=['t'])
    P = pd.read_csv(OUT / 'trends' / 'mm_common_hour.csv')
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    for a in (a1, a2):
        fs.strip(a)
    a1.plot(C.t, 100 * C.cm, '.', color=GREY, ms=3)
    c12 = C.set_index('t').cm.resample('12h').median()
    a1.plot(c12.index + pd.Timedelta('6h'), 100 * c12.to_numpy(), '-o', color=fs.INK, ms=3.5, lw=1.2)
    a1.set_ylabel('common response (%)')
    _dates(a1)
    a1.set_ylim(-4, 4)
    a1.set_title('(a) per sub-run (grey) and per 12 h (black)', loc='left', fontsize=fs.BASE_PT * 0.95)
    a2.errorbar(P.hour + 0.5, 100 * P['mean'], yerr=100 * P['sem'], fmt='o', color=fs.INK, ms=4, lw=1)
    a2.set_xlabel('hour of day')
    a2.set_xticks([0, 6, 12, 18, 24])
    a2.set_title('(b) by hour, trend removed', loc='left', fontsize=fs.BASE_PT * 0.95)
    fs.preliminary(a2)
    fs.fig_title(fig, 'All wall SiPMs breathe together: +-1 % day/night, highest at 05:00',
                 'Median over 28 channels of the MM-tagged response (C ch2 and wall D group 4 excluded)')
    return fs.save(fig, FIG / 'daynight', data={'series': C, 'hour': P})


def noise_dose():
    N = pd.read_csv(OUT / 'trends' / 'noise_table.csv', parse_dates=['t'])
    F = pd.read_csv(OUT / 'trends' / 'noise_fits.csv')
    Q = N[N.quiet]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for a in (a1, a2):
        fs.strip(a)
    keep = ~Q.apply(lambda r: (r.arm, r.ch) in DRIFT, axis=1)
    W = Q[keep].groupby(['run', 'arm'], as_index=False).agg(excess=('excess_mV2', 'median'),
                                                             phi=('cum_protons', 'first'), epoch=('epoch', 'first'))
    W['phi'] /= 1e18
    for arm in ARMS:
        x = W[W.arm == arm]
        a1.plot(x.phi, x.excess, linestyle='none', marker=fs.DET_MARKER[arm], color=fs.DET_COLOR[arm], ms=3.5,
                label=f'wall {arm}')
        f = F[(F.arm == arm) & (F.ch == 0)].iloc[0]
        for ep in (1, 2):
            lo = 0.0 if (ep == 1 and arm in 'CD') else f[f'phi{ep}_lo']
            xx = np.linspace(lo, f[f'phi{ep}_hi'], 20)
            a1.plot(xx, f[f'offset{ep}'] + f[f'slope{ep}'] * xx, '-' if lo == f[f'phi{ep}_lo'] else ':',
                    color=fs.DET_COLOR[arm], lw=1.0, alpha=0.7)
    for (arm, ch), lab in DRIFT.items():
        x = Q[(Q.arm == arm) & (Q.ch == ch)]
        a1.plot(x.cum_protons / 1e18, x.excess_mV2, '.', color=fs.DET_COLOR[arm], ms=2.0, alpha=0.6)
        a1.annotate(lab, (x.cum_protons.max() / 1e18, x.excess_mV2.iloc[-5:].median()), xytext=(4, -2),
                    textcoords='offset points', color=fs.DET_COLOR[arm], fontsize=fs.BASE_PT * 0.85)
    a1.axhline(0, color=fs.LINE, lw=0.8)
    a1.set_xlim(0, 4.7)
    a1.set_xlabel('protons on target since 1 July (10$^{18}$)')
    a1.set_ylabel(r'excess variance $\sigma^2_{wall}-\sigma^2_{PMT}$ (mV$^2$)')
    a1.legend(loc='upper left')
    a1.set_title('(a) dark noise against dose', loc='left', fontsize=fs.BASE_PT * 0.95)
    A = Q.groupby('run', as_index=False).agg(t=('t', 'first'), wall=('noise_mV', 'median'),
                                              pmt=('floor_mV', 'first'), liq=('liq_mV', 'first'))
    a2.plot(A.t, A.wall, '.', color=fs.ACCENT, ms=3.5, label='wall SiPMs (median of 32)')
    a2.plot(A.t, A.pmt, '.', color=fs.MUTED, ms=3.5, label='plastic PMTs (median of 8)')
    a2.plot(A.t, A.liq, '.', color=fs.COPPER, ms=3.5, label='liquid PMTs (median of 4)')
    a2.set_ylabel('baseline rms before the flash (mV)')
    _dates(a2, 7)
    a2.legend(loc='upper left')
    a2.set_title('(b) the same digitisers, PMT channels as control', loc='left', fontsize=fs.BASE_PT * 0.95)
    fs.preliminary(a2, 'lower right')
    fs.fig_title(fig, 'SiPM dark noise grows with dose; wall A starts with a head start',
                 'Quiet-configuration runs only. Lines: fits per epoch (the PMT floor steps on 22 July); dotted: C and D extrapolated to zero')
    return fs.save(fig, FIG / 'noise_dose', data={'walls': W, 'absolute': A})


def noise_channels():
    F = pd.read_csv(OUT / 'trends' / 'noise_fits.csv')
    F = F[F.ch > 0].copy()
    # excess on 9-10 July (first five quiet runs) against the growth over 22 July - 10 August
    fig, ax = fs.figure(figsize=(6.8, 4.4))
    for arm in ARMS:
        x = F[F.arm == arm]
        ax.errorbar(x.start1_mV2, x.slope2, yerr=x.slope2_err, fmt=fs.DET_MARKER[arm],
                    color=fs.DET_COLOR[arm], ms=5, lw=0.8, label=f'wall {arm}')
    for (arm, ch), lab in list(DRIFT.items()) + [(('B', 8), 'B ch8'), (('D', 5), 'D ch5')]:
        r = F[(F.arm == arm) & (F.ch == ch)].iloc[0]
        ax.annotate(lab, (r.start1_mV2, r.slope2), xytext=(6, -4), textcoords='offset points',
                    color=fs.DET_COLOR[arm], fontsize=fs.BASE_PT * 0.85)
    ax.set_xlabel('excess dark-noise variance on 9-10 July (mV$^2$)')
    ax.set_ylabel('growth, 22 Jul-10 Aug (mV$^2$ per 10$^{18}$ p)')
    ax.axhline(0, color=fs.LINE, lw=0.8)
    ax.legend(loc='upper right')
    fs.preliminary(ax, 'lower right')
    fs.title(ax, 'Wall A starts noisy; every SiPM but two grows at a similar rate',
             'One point per SiPM. B ch8 and D ch5 were noisy at the start and quietened during the first week')
    return fs.save(fig, FIG / 'noise_channels', data=F)


def main() -> int:
    fs.use()
    for f in (ends_trend, change_per_channel, daynight, noise_dose, noise_channels):
        f()
    return 0


if __name__ == '__main__':
    sys.exit(main())
