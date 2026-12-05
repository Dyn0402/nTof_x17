#!/usr/bin/env python
"""sipm.py -- Q5 (brief): SiPM channels (FEU 6) after the flash, runs 45-47 (30 Nov 2025).

The DAQ self-triggers on the Micromegas (FEU 5). After every flash it records a burst of triggers spaced by a few
to tens of us, and then nothing for ~0.6-1.2 s until the next PS cycle. The first trigger of a burst is taken as
the flash time (the MMs self-trigger on the flash itself; checked from the MM amplitude). For every later event
of the burst we take the SiPM level (mean over the 64 live SiPM channels and over the samples) against the time
since the first trigger. Run 45: 400 samples x 60 ns, SiPMs straight into the gain-2 stage (CSA and shaper
bypassed); run 46: the same with 24 samples; run 47: 24 samples, SiPMs through CSA + shaper.
The SiPM baseline is the median level of events more than 100 ms after their burst start (the start of the next
burst cannot be seen, so we use the events with the largest delay as the baseline when no event > 100 ms exists).
Output: results/sipm_recovery.csv, out/sipm/sipm_recovery.png.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nov_io as io  # noqa: E402

GAP_S = 0.1


def run_curve(run):
    mm = io.load(run, 0, 5)
    sp = io.load(run, 0, 6)
    cm, eid, ts, _ = mm
    cs, eid6, ts6, _ = sp
    n = min(len(eid), len(eid6))
    assert np.all(eid[:n] == eid6[:n])
    t = ts[:n] * 1e-8
    live = np.where(cs.max(axis=(0, 2)) > 0)[0]
    s = cs[:n][:, live].astype(np.float32)
    lvl = s.mean(axis=(1, 2))
    rail = (cs[:n][:, live] >= 4090).mean(axis=(1, 2))
    mmlvl = cm[:n].astype(np.float32).mean(axis=(1, 2))
    start = np.r_[True, np.diff(t) > GAP_S]
    bid = np.cumsum(start) - 1
    t0 = t[start][bid]
    dt = t - t0
    return pd.DataFrame(dict(run=run, event=eid[:n], t=t, dt_ms=dt * 1e3, burst=bid, first=start,
                             sipm_level=lvl, sipm_rail=rail, mm_level=mmlvl))


def main():
    dfs = [run_curve(r) for r in (45, 46, 47)]
    df = pd.concat(dfs)
    df.to_csv(os.path.join(io.results_dir(), 'sipm_recovery.csv'), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    rows = []
    for r, d in df.groupby('run'):
        first = d[d['first']]
        late = d[~d['first']]
        bins = np.logspace(-3, 3, 40)
        idx = np.digitize(late.dt_ms, bins)
        med = [np.median(late.sipm_level[idx == i]) if (idx == i).sum() >= 3 else np.nan for i in range(1, len(bins))]
        rl = [np.mean(late.sipm_rail[idx == i]) if (idx == i).sum() >= 3 else np.nan for i in range(1, len(bins))]
        bc = np.sqrt(bins[1:] * bins[:-1])
        ax[0].semilogx(bc, med, 'o-', ms=3, label=f'run {r}')
        ax[1].semilogx(bc, rl, 'o-', ms=3, label=f'run {r}')
        # time at which the rail fraction first falls below 0.5 and 0.05
        rl = np.array(rl)
        ok = np.isfinite(rl)
        t50 = bc[ok][np.argmax(rl[ok] < 0.5)] if (rl[ok] < 0.5).any() else np.nan
        t05 = bc[ok][np.argmax(rl[ok] < 0.05)] if (rl[ok] < 0.05).any() else np.nan
        rows.append(dict(run=r, n_bursts=int(d['first'].sum()), n_events=len(d), mm_first_level=first.mm_level.median(),
                         mm_other_level=late.mm_level.median(), sipm_first_rail=first.sipm_rail.mean(),
                         t_rail_below_50pct_ms=t50, t_rail_below_5pct_ms=t05, max_dt_ms=late.dt_ms.max()))
    ax[0].set_xlabel('time since the first trigger of the burst (ms)')
    ax[0].set_ylabel('SiPM level (ADC, mean of 64 ch)')
    ax[1].set_xlabel('time since the first trigger of the burst (ms)')
    ax[1].set_ylabel('fraction of SiPM samples at the rail')
    for a in ax:
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(io.out_dir('sipm'), 'sipm_recovery.png'), dpi=120)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(io.results_dir(), 'sipm_recovery_summary.csv'), index=False)
    print(s.round(3).to_string())


if __name__ == '__main__':
    main()
