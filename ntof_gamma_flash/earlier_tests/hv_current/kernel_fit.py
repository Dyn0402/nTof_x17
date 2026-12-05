#!/usr/bin/env python3
"""kernel_fit.py -- response of the HV-monitor current readback to one beam pulse, per HV crate.

Model, per sub-run s, sample time t (1 s readback):  imon(t) = b_s + sum_k h_k * P(t - k),
P(t) = protons [1e12] logged in the 1-s interval ending at t (n_TOF bunch log), k = -5..+20 s.  Least squares over many
sub-runs at once (one free baseline per sub-run), so overlapping pulses are deconvolved.  sum_k h_k [uA s per 1e12 p]
= charge per 1e12 protons [uC].  The normalised kernel is the template of the matched-filter estimator in
reduce_earlier.py.  Crates:
  CEA crate (Feb runs >= 17, resist 2:0 / 1:1):  Feb sub-runs with a clear signal (plain > 2 nC per 1e12 p).
  n_TOF crate (May 5:x; also July 5:x):  May signals are too small to fit a kernel, so the template is fitted on July
     production data (run_150-158, chambers A and C, clean channels), same crate, same DAQ software and 1 s polling.
Output: results/readback_kernels.csv, figures/readback_kernels.png"""
import sys, os, glob, csv
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import earlier_lib as L

K = np.arange(-5, 21)
JULY_HV = f'{L.WD}/nTof_x17/gamma_flash/hvmon'
JULY_INT = '/media/dylan/data/x17/beam_july/slow_control/beam_intensity'


def july_pulses():
    ts, v = [], []
    for p in sorted(glob.glob(f'{JULY_INT}/beam_intensity_2026-*.csv')):
        for r in csv.DictReader(open(p)):
            try: x = float(r['intensity_e10']); t = float(r['unix_ts'])
            except (KeyError, ValueError): continue
            if x > L.PULSE_E10_MIN: ts.append(t); v.append(x)
    o = np.argsort(ts); return np.asarray(ts)[o], np.asarray(v)[o]


def fit(blocks):
    ns = len(blocks); nk = K.size
    X = np.vstack([np.hstack([Xb, np.eye(ns)[np.full(Xb.shape[0], j)]]) for j, (Xb, y) in enumerate(blocks)])
    Y = np.concatenate([y for _, y in blocks])
    p, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ p; s2 = res @ res / (len(Y) - X.shape[1])
    cv = s2 * np.linalg.pinv(X.T @ X)
    return p[:nk], np.sqrt(np.diag(cv)[:nk]), cv[:nk, :nk]


def design(t, i, PT, PV):
    tt = np.round(t).astype(np.int64)
    t0, t1 = tt.min() - 25, tt.max() + 25
    grid = np.zeros(t1 - t0 + 1)
    a0, b0 = np.searchsorted(PT, t0), np.searchsorted(PT, t1)
    np.add.at(grid, np.ceil(PT[a0:b0]).astype(np.int64) - t0, PV[a0:b0] / 100.0)
    return np.stack([grid[tt - t0 - k] for k in K], axis=1), i - np.median(i)


def main():
    a = pd.read_csv(f'{L.RES}/flash_charge_earlier_subruns.csv').fillna({'flags': ''})
    out, rows = {}, []
    # CEA crate, Feb
    PT, PV, cov = L.load_pulses('feb_beam')
    s = a[(a.campaign == 'feb_beam') & (a.n >= 17) & (a.pulse_rate_hz > 0.1) & (a.n_pulses >= 30) & (a['flags'] == '') & (a.q_plain_per_1e12p_nc > 2)]
    blocks = []
    for _, r in s.iterrows():
        d = L.read_hv(f'{L.HVROOT}/feb_beam/{r.run}/{r.subrun}/hv_monitor.csv')
        rc = L.det_channels(L.run_config('feb_beam', r.run))[r.det][0]
        m = np.isfinite(d[rc + ' imon']) & (np.abs(d[rc + ' vmon'] - r.resist_v) < 1)
        blocks.append(design(d['t'][m], d[rc + ' imon'][m], PT, PV))
    out['CEA (Feb)'] = (fit(blocks), len(blocks))
    # n_TOF crate, July production
    PT, PV = july_pulses()
    j = pd.read_csv(os.path.join(L.HERE, '..', '..', 'charge_configs', 'results', 'flash_charge_all_subruns.csv'))
    j = j[j.run.isin([f'run_{n}' for n in range(150, 159)]) & j.det.isin(['A', 'C']) & (j.quality == 'ok')]
    blocks = []
    for _, r in j.iterrows():
        p = f'{JULY_HV}/{r.run}/{r.subrun}/hv_monitor.csv'
        if not os.path.exists(p): continue
        d = L.read_hv(p); rc = {'A': '5:1', 'C': '5:3'}[r.det]
        m = np.isfinite(d[rc + ' imon']) & (np.abs(d[rc + ' vmon'] - r.resist_v) < 1)
        if m.sum() < 60: continue
        blocks.append(design(d['t'][m], d[rc + ' imon'][m], PT, PV))
    out['n_TOF (July A,C)'] = (fit(blocks), len(blocks))
    fig, ax = plt.subplots(figsize=(7, 4))
    for lab, ((h, eh, cv), ns) in out.items():
        pos = K >= -1
        tot = h[pos].sum(); etot = np.sqrt(cv[np.ix_(pos, pos)].sum())
        print(lab, ns, 'sub-runs; sum h(k>=-1) = %.2f +- %.2f nC per 1e12 p' % (tot * 1e3, etot * 1e3))
        print('   h/sum:', ' '.join('%d:%.3f' % (k, x / tot) for k, x in zip(K, h)))
        for k, x, e in zip(K, h, eh): rows.append(dict(crate=lab, lag_s=k, h_ua_s_per_1e12p=x, err=e, h_norm=x / tot, n_subruns=ns))
        ax.errorbar(K, h / tot, eh / tot, fmt='-o', ms=3, label=f'{lab}: {ns} sub-runs')
    ax.axhline(0, color='grey', lw=.6); ax.set_xlabel('lag of readback sample after logged pulse [s]'); ax.set_ylabel('response / sum')
    ax.set_title('HV-monitor readback response to one pulse (deconvolved)', fontsize=9); ax.legend(fontsize=7); ax.grid(alpha=.3)
    os.makedirs(L.OUTFIG, exist_ok=True); fig.tight_layout(); fig.savefig(f'{L.OUTFIG}/readback_kernels.png', dpi=120)
    pd.DataFrame(rows).to_csv(f'{L.RES}/readback_kernels.csv', index=False)


if __name__ == '__main__':
    main()
