#!/usr/bin/env python
"""distance.py -- Q1: the flash before (runs 80, 81: ~20 cm from the beam pipe) and after (run 84: ~5 cm) the move.

All three runs: PS-pickup trigger, no target, DREAM 600 fC range, 180 ns peaking, 50 us CSA, 500 samples x 20 ns,
latency 12; the cfg_cpy of runs 80 and 84 are identical (run 81 differs only in the HIT width, register 1 bit 10,
which does not touch the analog chain). HV last set on 1 Dec (plein R2 460 V, strip R1/R2 490 V, drift 600 V);
the logbook records no change after that.

There is no bunch-intensity record for 4 Dec 2025 on the desktop, so the per-event intensity is unknown. The
flash events form one broad distribution (factor ~5 between its 10th and 90th percentiles) with no dedicated /
parasitic split. We compare runs therefore by (a) the mean over flash events, (b) the ratio of quantiles of the
per-event sum (Q-Q ratio, which is a constant if only a scale changed), with bootstrap errors.

Observables per group (strip_x, strip_y, plein_x, plein_y): mean charge per channel (fC, lower bound: railed
channels counted at their clipped area), rail fraction, mean rail duration, unrailed-channel mean, the late
charge (3 us to the end of the window, i.e. ~3-9.5 us after the onset), and the channel profile.
Writes results/distance.csv, results/distance_qq.csv and figures in out/distance/.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nov_io as io  # noqa: E402
from analyze_runs import adc_ns_per_fc, classify, load  # noqa: E402

RUNS = {'80': [80], '81': [81], '80+81': [80, 81], '84': [84]}
rng = np.random.default_rng(1)


def per_event(run):
    d = load(run)
    cls, tot, _ = classify(d, run, plot=False)
    k = adc_ns_per_fc(float(d['gain_fC']), run)
    none = cls == 'none'
    corr3 = d['area3'][none].mean(axis=0) if none.sum() >= 3 else 0
    corra = d['area_all'][none].mean(axis=0) if none.sum() >= 3 else 0
    f = cls != 'none'
    q3 = (d['area3'][f] - corr3) / k
    qall = (d['area_all'][f] - corra) / k
    return dict(q3=q3, qlate=qall - q3, rail=d['nrail'][f] > 0, dur=d['nrail'][f] * d['dt'],
                conn_wf=d['conn_wf'][f], ts=d['timestamp'][f], fileidx=d['fileidx'][f], n_none=int(none.sum()),
                n=int(f.sum()), dt=float(d['dt']), t_on=int(d['t_on']), k=k)


def boot(x, fn, n=400):
    v = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return np.std(v)


def main():
    ev = {}
    for lab, runs in RUNS.items():
        parts = [per_event(r) for r in runs]
        e = {kk: np.concatenate([p[kk] for p in parts]) for kk in ('q3', 'qlate', 'rail', 'dur', 'conn_wf', 'fileidx')}
        e['n'] = sum(p['n'] for p in parts)
        e['n_none'] = sum(p['n_none'] for p in parts)
        e['dt'] = parts[0]['dt']
        ev[lab] = e
    rows = []
    for lab, e in ev.items():
        for g in list(io.GROUPS) + ['all']:
            ch = io.group_channels(g) if g != 'all' else np.arange(io.NCH)
            q = e['q3'][:, ch]
            qe = q.mean(axis=1)
            rr = e['rail'][:, ch]
            rows.append(dict(set=lab, group=g, n_flash=e['n'], n_none=e['n_none'],
                             q_mean_fC=qe.mean(), q_mean_err=qe.std() / np.sqrt(len(qe)),
                             q_median_ev_fC=np.median(qe),
                             q_unrailed_fC=q[~rr].mean(), rail_frac=rr.mean(),
                             rail_dur_ns=e['dur'][:, ch][rr].mean() if rr.any() else 0,
                             late_fC=e['qlate'][:, ch].mean(), late_over_prompt=e['qlate'][:, ch].mean() / q.mean(),
                             ev_rel_rms=qe.std() / qe.mean()))
    df = pd.DataFrame(rows)
    # ratios after/before
    out = []
    for g in df.group.unique():
        for ref in ('80', '81', '80+81'):
            a = df[(df.set == '84') & (df.group == g)].iloc[0]
            b = df[(df.set == ref) & (df.group == g)].iloc[0]
            r = a.q_mean_fC / b.q_mean_fC
            err = r * np.hypot(a.q_mean_err / a.q_mean_fC, b.q_mean_err / b.q_mean_fC)
            out.append(dict(group=g, ref=ref, ratio_q_mean=r, ratio_err=err,
                            ratio_unrailed=a.q_unrailed_fC / b.q_unrailed_fC,
                            rail_after=a.rail_frac, rail_before=b.rail_frac,
                            ratio_rail_dur=a.rail_dur_ns / b.rail_dur_ns if b.rail_dur_ns else np.nan,
                            ratio_late=a.late_fC / b.late_fC))
    rat = pd.DataFrame(out)
    # Q-Q ratio of the per-event sum over all channels
    qq = []
    pcts = np.arange(10, 91, 10)
    for ref in ('80', '81', '80+81'):
        A = ev['84']['q3'].sum(axis=1)
        B = ev[ref]['q3'].sum(axis=1)
        for p in pcts:
            r = np.percentile(A, p) / np.percentile(B, p)
            err = np.std([np.percentile(A[rng.integers(0, len(A), len(A))], p) /
                          np.percentile(B[rng.integers(0, len(B), len(B))], p) for _ in range(300)])
            qq.append(dict(ref=ref, pct=p, ratio=r, err=err))
    qq = pd.DataFrame(qq)
    # stability within run 84 (file 000 / 003 / 006 / 009 ~ 0 h, 1.2 h, 2.4 h, 3.6 h) and 80 vs 81
    stab = []
    for lab in ('84', '80+81'):
        e = ev[lab]
        for fi in np.unique(e['fileidx']):
            m = e['fileidx'] == fi
            stab.append(dict(set=lab, fileidx=int(fi), n=int(m.sum()), q_mean_fC=e['q3'][m].mean(),
                             err=e['q3'][m].mean(axis=1).std() / np.sqrt(m.sum()), rail=e['rail'][m].mean()))
    stab = pd.DataFrame(stab)
    df.to_csv(os.path.join(io.results_dir(), 'distance.csv'), index=False)
    rat.to_csv(os.path.join(io.results_dir(), 'distance_ratios.csv'), index=False)
    qq.to_csv(os.path.join(io.results_dir(), 'distance_qq.csv'), index=False)
    stab.to_csv(os.path.join(io.results_dir(), 'distance_stability.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(df.round(3).to_string())
        print(rat.round(3).to_string())
        print(qq.pivot(index='pct', columns='ref', values='ratio').round(3).to_string())
        print(stab.round(3).to_string())

    od = io.out_dir('distance')
    # figure 1: per-event sum distributions
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for lab in ('80', '81', '84'):
        s = ev[lab]['q3'].sum(axis=1) / 1e3
        ax[0].hist(s, bins=np.linspace(0, 300, 61), histtype='step', density=True, label=f'run {lab} ({len(s)} ev)')
    ax[0].set_xlabel('flash charge, sum of 448 channels, 0-3 us (pC, lower bound)')
    ax[0].set_ylabel('events (normalised)')
    ax[0].legend()
    for ref in ('80', '81'):
        x = qq[qq.ref == ref]
        ax[1].errorbar(x.pct, x.ratio, x.err, marker='o', label=f'84 / {ref}')
    ax[1].set_xlabel('percentile of the per-event sum')
    ax[1].set_ylabel('quantile ratio, 5 cm / 20 cm')
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(od, 'distance_distributions.png'), dpi=120)
    plt.close(fig)
    # figure 2: channel profiles
    fig, ax = plt.subplots(4, 1, figsize=(10, 10))
    for a, g in zip(ax, io.GROUPS):
        ch = io.group_channels(g)
        for lab in ('80+81', '84'):
            p = ev[lab]['q3'][:, ch].mean(axis=0)
            a.plot(np.arange(len(ch)), p, lw=0.8, label=f'{lab} (mean {p.mean():.0f} fC)')
            r = ev[lab]['rail'][:, ch].mean(axis=0)
            a.plot(np.arange(len(ch)), r * p.max(), lw=0.5, ls=':', label=f'{lab} rail fraction (scaled)')
        a.set_title(f'{g}: connectors {io.GROUPS[g]}; channel index along the connector(s)', fontsize=9)
        a.set_ylabel('fC / ch (lower bound)')
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(od, 'distance_profiles.png'), dpi=120)
    plt.close(fig)
    # figure 3: mean time profile per group
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = (np.arange(ev['84']['conn_wf'].shape[2]) - ev['84']['conn_wf'].shape[2] * 0) * ev['84']['dt'] / 1e3
    for lab, ls in (('80+81', '--'), ('84', '-')):
        m = ev[lab]['conn_wf'].mean(axis=0)
        for kk in range(7):
            ax[0].plot(t, m[kk], ls=ls, lw=0.7, color=f'C{kk}', label=f'c{kk + 1}' if lab == '84' else None)
            ax[1].semilogy(t, np.clip(m[kk] / m[kk].max(), 1e-4, None), ls=ls, lw=0.7, color=f'C{kk}')
    ax[0].set_xlim(0, 3)
    ax[0].set_xlabel('time in window (us); solid 84 (5 cm), dashed 80+81 (20 cm)')
    ax[0].set_ylabel('mean ADC per channel')
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel('time (us)')
    ax[1].set_ylabel('normalised')
    fig.tight_layout()
    fig.savefig(os.path.join(od, 'distance_timeprofile.png'), dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    main()
