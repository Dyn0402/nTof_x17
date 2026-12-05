#!/usr/bin/env python
"""analyze_runs.py -- per-run flash observables of the Nov-Dec 2025 test, from the caches of summarize.py.

    ../../../.venv/bin/python analyze_runs.py 79 80 81 84 ...

Event classes. The PS-pickup trigger fires on PS cycles with and without an n_TOF pulse. The per-event sum of
area3 over all 448 channels separates them: 'none' (no flash) below 10 % of the run's 90th percentile of that
sum, and the flash events above ('all'). A dedicated / parasitic split at the largest gap in log(sum) is
available (split_classes=True) but is OFF: the per-event sums form one broad distribution (factor ~5 between the
10th and 90th percentiles) with no bimodality in any run, so a split only cuts off the low tail. There is no
bunch-intensity record for these dates. Histograms: out/classes/run_<N>.png.

Charge. area3 (ADC*ns over [t_on - 2 samples, + 3 us]) is converted with the DREAM shaper model of
MX17_Geant (as in dream_lowgain/dream_response.py): the unit-peak impulse response has an area of 306.1 ns at
180 ns peaking (runs 79+) and 129.3 ns at 76 ns peaking (PS-trigger runs up to 77), and the peak scale is
4096/range ADC per fC (6.83 at 600 fC, 20.5 at 200 fC). So Q[fC] = area3 / (area_unit * 4096/range).
Every channel-event is first corrected by the mean area3 of the same channel in the 'none' events of the run
(the baseline-method bias, about 0 to -2 fC per channel). Railed channels (any sample >= 4090) give lower
bounds; we report the mean over all channels ("lower bound") and the rail fraction and rail duration.

Writes results/run_summary.csv (one row per run x class x group) and results/run_channel_profile_<N>.csv.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nov_io as io  # noqa: E402

RT = None


def adc_ns_per_fc(gain_fc, run=None):
    """ADC*ns per fC: (area of the unit-peak shaper response, 129.3 ns at 76 ns peaking, 306.1 ns at 180 ns)
    x (4096 / input range)."""
    global RT
    if RT is None:
        RT = io.runtable()
    area = float(RT.loc[run, 'area_unit_ns']) if run is not None else 306.1
    return area * 4096.0 / gain_fc


def load(run):
    return dict(np.load(os.path.join(io.cache_dir(), f'run_{run}.npz')))


def classify(d, run, plot=True, split_classes=False):
    tot = d['area3'].sum(axis=1)
    p90 = np.percentile(tot, 90)
    flash = tot > 0.1 * p90
    cls = np.where(flash, 'all', 'none').astype(object)
    lt = np.log(tot[flash])
    split = None
    if split_classes and flash.sum() >= 6:
        s = np.sort(lt)
        gaps = np.diff(s)
        # only gaps that leave >= 2 events on each side
        gaps[:1] = 0
        gaps[-1:] = 0
        i = int(np.argmax(gaps))
        if np.exp(s[i + 1] - s[i]) > 1.0 and np.exp(np.median(s[i + 1:]) - np.median(s[:i + 1])) > 1.4:
            split = np.exp(0.5 * (s[i] + s[i + 1]))
            cls[flash & (tot > split)] = 'ded'
            cls[flash & (tot <= split)] = 'par'
    if plot:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        k = 1.0 / adc_ns_per_fc(d['gain_fC'], run) / 1e3
        ax.hist(tot * k, bins=80)
        if split:
            ax.axvline(split * k, color='r')
        ax.axvline(0.1 * p90 * k, color='k', ls=':')
        ax.set_xlabel('sum over 448 channels of area3 (pC, lower bound)')
        ax.set_title(f'run {run}: events by class {dict(zip(*np.unique(cls, return_counts=True)))}', fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(io.out_dir('classes'), f'run_{run}.png'), dpi=110)
        plt.close(fig)
    return cls, tot, split


def summarize_run(run):
    d = load(run)
    cls, tot, split = classify(d, run)
    k = adc_ns_per_fc(float(d['gain_fC']), run)
    none = cls == 'none'
    corr = d['area3'][none].mean(axis=0) if none.sum() >= 3 else np.zeros(d['area3'].shape[1])
    q = (d['area3'] - corr) / k               # fC per channel-event
    rail = d['nrail'] > 0
    rows = []
    prof = {}
    for c in sorted(set(cls)):
        if c == 'none':
            continue
        m = cls == c
        for g in io.GROUPS:
            ch = io.group_channels(g)
            qq = q[m][:, ch]
            rr = rail[m][:, ch]
            dur = d['nrail'][m][:, ch] * d['dt']
            rows.append(dict(run=run, cls=c, group=g, n_ev=int(m.sum()), n_none=int(none.sum()),
                             q_mean_fC=qq.mean(), q_med_fC=np.median(qq),
                             q_ev_rms_rel=(qq.mean(axis=1).std() / max(qq.mean(), 1e-9)),
                             q_unrailed_mean_fC=qq[~rr].mean() if (~rr).any() else np.nan,
                             rail_frac=rr.mean(), rail_dur_ns=dur[rr].mean() if rr.any() else 0.0,
                             peak_med_adc=np.median(d['peak'][m][:, ch]),
                             tpk_med_ns=np.median(d['tpk'][m][:, ch] - d['t_on']) * d['dt'],
                             corr_none_fC=corr[ch].mean() / k, gain_fC=float(d['gain_fC']), dt=float(d['dt']),
                             t_on=int(d['t_on'])))
        prof[c] = pd.DataFrame(dict(channel=np.arange(q.shape[1]), q_mean_fC=q[m].mean(axis=0),
                                    rail_frac=rail[m].mean(axis=0),
                                    rail_dur_ns=np.where(rail[m].any(axis=0),
                                                         (d['nrail'][m] * d['dt']).sum(axis=0) /
                                                         np.maximum(rail[m].sum(axis=0), 1), 0)))
    for c, p in prof.items():
        p.to_csv(os.path.join(io.results_dir(), f'run_channel_profile_{run}_{c}.csv'), index=False)
    return rows


def main():
    runs = [int(a) for a in sys.argv[1:]]
    path = os.path.join(io.results_dir(), 'run_summary.csv')
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    rows = []
    for r in runs:
        rows += summarize_run(r)
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~old.run.isin(runs)]
    df = pd.concat([old, new]).sort_values(['run', 'cls', 'group'])
    df.to_csv(path, index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 500):
        print(new.round(3).to_string())


if __name__ == '__main__':
    main()
