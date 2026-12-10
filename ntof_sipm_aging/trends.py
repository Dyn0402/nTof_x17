#!/usr/bin/env python3
"""
trends.py -- fit the time and dose trends of every wall SiPM from the tables of
``mm_tagged`` and ``ntof_side``.

    python -m ntof_sipm_aging.trends

Three probes, each fitted per channel:

1. **Trigger-free bar data** (``ntof/bars_run.csv``, 1-10 ms after the flash, 17 July - 10 August).
   ln A1 and ln A2 of each end against time: a straight line, the error from the scatter of the
   runs about it.  The end ratio ln(A1/A2) is fitted the same way: it is the probe that is blind
   to anything common to both ends (temperature, the particle spectrum, the scintillator bar).
2. **MM-tagged response** (``mm/residuals_subrun.csv``, 27 July - 10 August).  The position-free
   residual of ln(a cos) per sub-run, fitted with a line plus a 24-hour cosine (temperature).
   The common mode (median over all channels but the two that drift) is fitted the same way, and
   each channel's slope is also given relative to it.
3. **Dark noise** (``ntof/noise_run.csv``, 9 July - 10 August).  The excess baseline variance
   sigma_wall^2 - sigma_PMT^2, where sigma_PMT is the median rms of the eight plastic-PMT channels
   of the same run (the digitiser floor; PMT dark counts are negligible at this scale).  Fitted
   against cumulative protons on the runs in the quiet configuration (PMT floor < 1 mV and median
   wall rms < 1.5 mV), with one offset per floor epoch (the PMT floor steps from 0.575 to 0.63 mV
   on 22 July).

Writes ``OUT/trends/*.csv``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ntof_sipm_aging.common import ARMS, OUT, SUMMARIES, out_dir, run_table  # noqa: E402

T0_BARS = pd.Timestamp('2026-07-17')
T0_MM = pd.Timestamp('2026-07-27')
#: the two channels whose drift is individual (found by this study); excluded from the common mode
DRIFTERS = {('C', 0, 2), ('D', 3, 1)}
#: wall D group 4 sits on its trigger threshold: its MM-tagged medians follow the threshold
THRESHOLD_LIMITED = {('D', 3)}
#: noise epochs: 1 = 9-21 July (PMT floor 0.575 mV), 2 = 22 July - 10 August (0.63 mV).  Runs
#: 224524-224530 (21-22 July) are the change-over: the wall rms drops for a few runs, then settles.
FLOOR_STEP_RUN = 224524
EPOCH2_FROM = 224531


def days(t, t0):
    return (pd.to_datetime(t) - t0).dt.total_seconds().to_numpy() / 86400.0


def lin(x, y, w=None, extra=None):
    """Least squares y = X p; returns p, errors, chi2/dof.

    With weights the errors are scaled by sqrt(chi2/dof) when it exceeds 1; without weights
    they come from the scatter of the points about the fit.
    """
    cols = [np.ones_like(x), x] + ([] if extra is None else list(extra))
    X = np.stack(cols, 1)
    unweighted = w is None
    w = np.ones_like(y) if unweighted else w
    C = np.linalg.inv(X.T @ (X * w[:, None]))
    p = C @ (X.T @ (w * y))
    r = y - X @ p
    dof = max(len(y) - X.shape[1], 1)
    chi = float((r ** 2 * w).sum() / dof)
    scale = np.sqrt(chi) if unweighted else np.sqrt(max(chi, 1.0))
    return p, np.sqrt(np.diag(C)) * scale, chi


def bars_fits() -> pd.DataFrame:
    B = pd.read_csv(OUT / 'ntof' / 'bars_run.csv', parse_dates=['t'])
    B = B[(B.window == 'late') & B.t.notna()]
    rows = []
    for (a, g), x in B.groupby(['arm', 'g']):
        d = days(x.t, T0_BARS)
        span = d.max() - d.min()
        for q, lab in (('ln_e1', 'end 1'), ('ln_e2', 'end 2'), ('lnratio', 'ratio'), ('ln_gm', 'mean')):
            p, e, chi = lin(d, x[q].to_numpy())
            ch = 2 * g + (1 if lab == 'end 1' else 2) if lab.startswith('end') else None
            rows.append(dict(arm=a, g=g, quantity=lab, channel=ch, slope_pct_day=100 * p[1],
                             err_pct_day=100 * e[1], change_pct=100 * p[1] * span, span_days=span,
                             rms_pct=100 * float(np.std(x[q].to_numpy() - p[0] - p[1] * d)),
                             nsig=p[1] / e[1], n_runs=len(x)))
    return pd.DataFrame(rows)


def mm_fits() -> tuple:
    S = pd.read_csv(OUT / 'mm' / 'residuals_subrun.csv', parse_dates=['t'])
    S = S[(S['sample'] == 'all') & (S.n >= 100) & S.t.notna()]
    keep = ~S.apply(lambda r: (r.arm, r.g, r.end) in DRIFTERS or (r.arm, r.g) in THRESHOLD_LIMITED, axis=1)
    cm = S[keep].groupby('t').resid.median().rename('cm')
    S = S.join(cm, on='t')
    rows = []

    def fit(x, y, err, label):
        d = days(x.t, T0_MM)
        h = (x.t.dt.hour + x.t.dt.minute / 60).to_numpy()
        ex = [np.cos(2 * np.pi * h / 24), np.sin(2 * np.pi * h / 24)]
        p, e, chi = lin(d, y, 1 / err ** 2, ex)
        amp = float(np.hypot(p[2], p[3]))
        peak = float((np.degrees(np.arctan2(p[3], p[2])) / 15) % 24)
        return dict(label=label, slope_pct_day=100 * p[1], err_pct_day=100 * e[1],
                    change_pct=100 * p[1] * (d.max() - d.min()), diurnal_pct=100 * amp, diurnal_peak_h=peak,
                    chi2dof=chi, n=len(x))

    for (a, g, end), x in S.groupby(['arm', 'g', 'end']):
        r = fit(x, x.resid.to_numpy(), x.err.to_numpy(), f'{a}{2 * g + end}')
        r2 = fit(x, (x.resid - x.cm).to_numpy(), x.err.to_numpy(), '')
        r.update(arm=a, g=g, end=end, channel=2 * g + end, rel_slope_pct_day=r2['slope_pct_day'],
                 rel_err_pct_day=r2['err_pct_day'], rel_change_pct=r2['change_pct'],
                 threshold_limited=(a, g) in THRESHOLD_LIMITED)
        rows.append(r)
    C = cm.reset_index()
    common = fit(C, C.cm.to_numpy(), np.full(len(C), 0.005), 'common')
    # hour-of-day profile of the common mode after removing the line
    d = days(C.t, T0_MM)
    p, _, _ = lin(d, C.cm.to_numpy())
    prof = (pd.Series(C.cm.to_numpy() - p[0] - p[1] * d, index=C.t.dt.hour).groupby(level=0)
            .agg(['mean', 'sem', 'size']).reset_index().rename(columns={'t': 'hour'}))
    return pd.DataFrame(rows), pd.DataFrame([common]), prof, C


def noise_table() -> pd.DataFrame:
    """Per run: PMT floor and excess variance per wall channel, quiet configuration only."""
    rt = run_table().set_index('run')
    rows = []
    for f in sorted(SUMMARIES.glob('summary_*.npz')):
        z = np.load(f)
        if 'noise_mV' not in z.files or not len(z['bunch']):
            continue
        run = int(f.stem.split('_')[1])
        ch = z['channels']
        nz = z['noise_mV']
        with np.errstate(all='ignore'):
            med = np.nanmedian(np.where(nz > 0, nz, np.nan), 0)
        floor = np.nanmedian(med[(ch[:, 0] >= 4) & (ch[:, 0] < 8)])
        liq = np.nanmedian(med[ch[:, 0] >= 8]) if np.isfinite(med[ch[:, 0] >= 8]).any() else np.nan
        for i, (d, c) in enumerate(ch):
            if d > 3 or not np.isfinite(med[i]):
                continue
            rows.append(dict(run=run, arm=ARMS[d], ch=int(c), noise_mV=med[i], floor_mV=floor, liq_mV=liq,
                             excess_mV2=med[i] ** 2 - floor ** 2))
    N = pd.DataFrame(rows)
    N = N.merge(rt[['t', 'cum_protons']].reset_index(), on='run', how='left')
    # two configurations (11-13 July, 16-21 July) put every wall channel at ~2.8 mV while the
    # PMTs stayed quiet: keep only runs whose median wall rms is below 1.5 mV
    wall_med = N.groupby('run').noise_mV.transform('median')
    N['quiet'] = (N.floor_mV < 1.0) & (wall_med < 1.5)
    N['epoch'] = np.where(N.run >= EPOCH2_FROM, 2, np.where(N.run >= FLOOR_STEP_RUN, 0, 1))
    N.loc[N.epoch == 0, 'quiet'] = False
    # single-run glitches: the run's median wall rms more than 2 % off the median of its 9 neighbours
    med = N[N.quiet].groupby('run').noise_mV.median()
    roll = med.rolling(9, center=True, min_periods=3).median()
    bad = list(med.index[(med / roll - 1).abs() > 0.02])
    # the same for the PMT floor, which enters every channel's excess
    fl = N[N.quiet].groupby('run').floor_mV.first()
    froll = fl.rolling(9, center=True, min_periods=3).median()
    bad += list(fl.index[(fl / froll - 1).abs() > 0.02])
    N.loc[N.run.isin(bad), 'quiet'] = False
    return N


def noise_fits(N: pd.DataFrame) -> pd.DataFrame:
    """Excess variance against cumulative protons, fitted per epoch, per wall (median of its channels
    but the two drifting ones) and per channel."""
    Q = N[N.quiet & N.cum_protons.notna()]
    keep = ~Q.apply(lambda r: (r.arm, r.ch) in {('C', 2), ('D', 7)}, axis=1)
    walls = (Q[keep].groupby(['run', 'arm'], as_index=False)
             .agg(excess_mV2=('excess_mV2', 'median'), cum_protons=('cum_protons', 'first'), epoch=('epoch', 'first')))
    groups = [((a, 0), x) for a, x in walls.groupby('arm')] + [((a, c), y) for (a, c), y in Q.groupby(['arm', 'ch'])]
    rows = []
    for (arm, ch), x in groups:
        r = dict(arm=arm, ch=ch)
        for ep in (1, 2):
            y = x[x.epoch == ep].sort_values('cum_protons')
            phi = y.cum_protons.to_numpy() / 1e18
            p, e, _ = lin(phi, y.excess_mV2.to_numpy())
            r.update({f'slope{ep}': p[1], f'slope{ep}_err': e[1], f'start{ep}_mV2': float(y.excess_mV2.iloc[:5].median()),
                      f'end{ep}_mV2': float(y.excess_mV2.iloc[-5:].median()), f'phi{ep}_lo': phi.min(),
                      f'phi{ep}_hi': phi.max(), f'n{ep}': len(y), f'offset{ep}': p[0]})
        r['zero_crossing_1e18'] = -r['offset1'] / r['slope1'] if r['slope1'] > 0 else np.nan
        rows.append(r)
    F = pd.DataFrame(rows)
    # wall A's head start, measured as a same-time difference to the mean of walls C and D, in units
    # of protons at C/D's own growth rate (epoch by epoch, so the floor cancels)
    W = F[F.ch == 0].set_index('arm')
    for ep in (1, 2):
        cd_start = W.loc[['C', 'D'], f'start{ep}_mV2'].mean()
        cd_end = W.loc[['C', 'D'], f'end{ep}_mV2'].mean()
        cd_slope = W.loc[['C', 'D'], f'slope{ep}'].mean()
        for arm in ARMS:
            d = 0.5 * (W.loc[arm, f'start{ep}_mV2'] - cd_start + W.loc[arm, f'end{ep}_mV2'] - cd_end)
            F.loc[(F.arm == arm) & (F.ch == 0), f'head_start{ep}_mV2'] = d
            F.loc[(F.arm == arm) & (F.ch == 0), f'head_start{ep}_1e18'] = d / cd_slope
    return F


def main() -> int:
    out = out_dir('trends')
    bars_fits().to_csv(out / 'bars_fits.csv', index=False)
    M, common, prof, C = mm_fits()
    M.to_csv(out / 'mm_fits.csv', index=False)
    common.to_csv(out / 'mm_common.csv', index=False)
    prof.to_csv(out / 'mm_common_hour.csv', index=False)
    C.to_csv(out / 'mm_common_series.csv', index=False)
    N = noise_table()
    N.to_csv(out / 'noise_table.csv', index=False)
    noise_fits(N).to_csv(out / 'noise_fits.csv', index=False)
    print(f'wrote {out}/bars_fits.csv, mm_fits.csv, mm_common*.csv, noise_table.csv, noise_fits.csv')
    return 0


if __name__ == '__main__':
    sys.exit(main())
