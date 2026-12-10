#!/usr/bin/env python3
"""
ntof_side.py -- per-run wall SiPM trends from the n_TOF data alone (no MM, no DREAM), which
reach back before the pass-1 production period.

    python -m ntof_sipm_aging.ntof_side

Inputs are the per-run products of ``ntof_scint_recovery`` (the flash_tail raw waveforms,
~40 bunches per run, two raw files):

``pulsehist_v3/pulsehist_<run>.npz`` (17 July - 10 August, 181 runs).
    ``BAR_r`` / ``BAR_g``: every coincidence of the two ends of a wall bar (both ends > 10 mV,
    |dt| <= 30 ns), as ln(A1/A2) and as the geometric mean sqrt(A1 A2); ``*_acc`` is the same
    with end 2 shifted by 500 ns (accidentals).  No hardware trigger is involved, so the
    trigger threshold cannot bias these.  We use the 1-10 ms window after the flash and the
    30-32 ms beam-off window (cosmic muons).  The particles at 1-10 ms are mostly Compton
    electrons from neutron-capture photons; that spectrum does not depend on the wall.
    Per run and bar: the median of ln(A1/A2) and of ln sqrt(A1 A2), accidentals subtracted.
    Then ln A1 = ln gm + r/2 and ln A2 = ln gm - r/2 give each end.

``summaries/summary_<run>.npz`` (1 July - 10 August, 299 runs).
    ``noise_mV``: the rms of each channel's pre-flash samples (1-9 us before the flash) per
    bunch.  A SiPM damaged by neutrons has a higher dark-count rate, which shows as a higher
    baseline rms.  ``nblk`` in the 30-32 ms window: zero-suppression blocks per bunch, a rate
    that includes dark pulses above the ZS threshold.

Writes ``OUT/ntof/bars_run.csv``, ``OUT/ntof/noise_run.csv``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ntof_sipm_aging.common import ARMS, PULSEHIST, SUMMARIES, out_dir, run_table  # noqa: E402

WINDOWS_US = {'late': (1e3, 1e4), 'cosmic': (3e4, 3.2e4)}


def _wmedian(centres: np.ndarray, h: np.ndarray) -> float:
    h = np.clip(h, 0, None)
    c = np.cumsum(h)
    if c[-1] <= 0:
        return np.nan
    i = np.searchsorted(c, 0.5 * c[-1])
    # linear interpolation inside the bin
    lo = c[i - 1] if i > 0 else 0.0
    w = centres[1] - centres[0] if len(centres) > 1 else 1.0
    frac = (0.5 * c[-1] - lo) / max(h[i], 1e-9)
    return float(centres[i] - 0.5 * w + frac * w)


def bars() -> pd.DataFrame:
    rows = []
    for f in sorted(PULSEHIST.glob('pulsehist_*.npz')):
        run = int(f.stem.split('_')[1])
        z = np.load(f)
        tc = z['tc_edges_us']
        lr_e = z['lr_edges']
        lr_c = 0.5 * (lr_e[1:] + lr_e[:-1])
        a_e = np.log(z['a_edges'])
        a_c = 0.5 * (a_e[1:] + a_e[:-1])
        BR = (z['BAR_r'] - z['BAR_r_acc']).sum(axis=(0, 4))         # (arm, bar, t, lr)
        BG = (z['BAR_g'] - z['BAR_g_acc']).sum(axis=(0, 4))         # (arm, bar, t, amp)
        for wn, (lo, hi) in WINDOWS_US.items():
            m = (tc[:-1] >= lo * 0.999) & (tc[1:] <= hi * 1.001)
            for a in range(4):
                for g in range(4):
                    hr = BR[a, g, m].sum(0)
                    hg = BG[a, g, m].sum(0)
                    n = float(hr.sum())
                    if n < 30:
                        continue
                    r = _wmedian(lr_c, hr)
                    lg = _wmedian(a_c, hg)
                    rows.append(dict(run=run, window=wn, arm=ARMS[a], g=g, n=n, lnratio=r, ln_gm=lg,
                                     ln_e1=lg + r / 2, ln_e2=lg - r / 2,
                                     n_bunch=int(z['n_par']) + int(z['n_ded'])))
    B = pd.DataFrame(rows)
    # statistical error on a median of ~n entries, from the width of the distribution: the
    # rms of ln ratio on the bars is ~0.5, of ln gm ~0.6 (checked on the sum of all runs)
    B['err_ratio'] = 1.2533 * 0.5 / np.sqrt(B.n)
    B['err_gm'] = 1.2533 * 0.6 / np.sqrt(B.n)
    return B


def noise() -> pd.DataFrame:
    rows = []
    for f in sorted(SUMMARIES.glob('summary_*.npz')):
        z = np.load(f)
        if 'noise_mV' not in z.files or not len(z['bunch']):
            continue
        run = int(f.stem.split('_')[1])
        ch = z['channels']
        nz = z['noise_mV']
        te = z['t_edges_us']
        mc = (te[:-1] >= 3e4 * 0.999)
        nb = z['nblk'][:, :, mc].sum(-1).astype(float) if mc.any() else None
        for i, (d, c) in enumerate(ch):
            if d > 3:
                continue
            x = nz[:, i]
            x = x[np.isfinite(x) & (x > 0)]
            if not len(x):
                continue
            rows.append(dict(run=run, arm=ARMS[d], ch=int(c), noise_mV=float(np.median(x)),
                             noise_iqr=float(np.subtract(*np.percentile(x, [75, 25]))),
                             nblk_cosmic=float(np.mean(nb[:, i])) if nb is not None else np.nan,
                             n_bunch=len(x)))
    return pd.DataFrame(rows)


def main() -> int:
    out = out_dir('ntof')
    rt = run_table()[['run', 't', 'cum_protons', 'protons', 'median_ppp']]
    B = bars().merge(rt, on='run', how='left')
    B.to_csv(out / 'bars_run.csv', index=False)
    N = noise().merge(rt, on='run', how='left')
    N.to_csv(out / 'noise_run.csv', index=False)
    print(f'wrote {out}/bars_run.csv ({len(B)} rows, {B.run.nunique()} runs), '
          f'noise_run.csv ({len(N)} rows, {N.run.nunique()} runs)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
