#!/usr/bin/env python3
"""Part 4: the July runs (no target in the beam) against August 224709 (3He capsule in).

  224302  beam on, live channel MMB, Ar/CF4/iso 88/10/2, DREAM run_12 (HV known for the last 41 %)
  224327  beam on, live channel MMA, Ar/iso 95/5,         DREAM run_18 (HV known throughout)
  224325  beam OFF, MMA live, the null for every statistic

Chamber and strip unknown for July; the HV ladders moved all four chambers together, so a
state is labelled by chamber A's (drift, resist) setpoints from the DREAM hv_monitor.csv.

Per (run, HV state, intensity class), with the same estimators as August:
  * the mean pulse aligned on the bunch's PKUP peak, with a linear pre-flash baseline;
  * onset (first departure of the mean from zero: 3 sigma of the mean's pre-flash noise,
    5-ns boxcar, searched backwards from the 30 % crossing), 10 % and 50 % edges;
  * shape metrics: early fraction (charge in [-1750, -1450] ns / charge in [-1800, 500] ns),
    50 % falling edge, tail fraction ([500, 3000] / [-1800, 500]);
  * fluctuations: pulse-window charge [-1760, -260] ns, PKUP-regressed variance minus the
    same window 8 us earlier (noise) -> q_eff = var/mean and 1/N_eff = var/mean^2.
For 224325 the bunches are aligned on the nominal PKUP position (13341 ns).

Writes results/july.json and figures july_*.png.

usage: t04_july.py [--data DIR]
"""
import argparse
import csv
import datetime as dt
import glob
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

from common import Aug, data_dir, fig_dir, RESULTS, MV_PER_COUNT_JUL, MV_PER_COUNT_AUG, \
    FC_PER_COUNT_NS_AUG

RUNS = {224302: dict(live='MMB', dream='run_12', gas='Ar/CF4/iso 88/10/2', beam=True),
        224327: dict(live='MMA', dream='run_18', gas='Ar/iso 95/5', beam=True),
        224325: dict(live='MMA', dream=None, gas='Ar/iso 95/5 (presumed)', beam=False)}
T_LO, T_HI = -12000, 16000
PULSE = (-1760, -260)
NOISE_SHIFT = -8000
SETTLE_S = 45


def wall_to_dt(w):
    hh, mm, ss = w[0] // 10000, (w[0] // 100) % 100, w[0] % 100
    d = w[1] - 1000000
    return dt.datetime(2000 + d // 10000, (d // 100) % 100, d % 100, hh, mm, ss)


def hv_table(D, dream):
    rows = []
    for fn in glob.glob(str(D / 'july_hv' / dream / '*' / 'hv_monitor.csv')):
        with open(fn) as f:
            for r in csv.DictReader(f):
                try:
                    rows.append((dt.datetime.strptime(r['timestamp'], '%Y-%m-%d %H:%M:%S').timestamp(),
                                 float(r['9:0 v0']), float(r['5:1 v0']), float(r['5:2 v0']),
                                 float(r['5:3 v0']), float(r['5:4 v0'])))
                except (ValueError, KeyError):
                    continue
    a = np.array(sorted(rows))
    return a


def assign_states(ts, hv):
    """Per bunch: (driftA, resistA, resistB, resistC, resistD) or None, with settling cut."""
    out = [None] * len(ts)
    if hv is None or len(hv) == 0:
        return out
    idx = np.searchsorted(hv[:, 0], ts)
    # last change time before each sample
    st = hv[:, 1:]
    change = np.r_[True, np.any(np.diff(st, axis=0) != 0, axis=1)]
    last_change = np.maximum.accumulate(np.where(change, hv[:, 0], -np.inf))
    for i, (t, k) in enumerate(zip(ts, idx)):
        k = min(max(k - 1, 0), len(hv) - 1)
        if abs(hv[k, 0] - t) > 10:
            continue
        if t - last_change[k] < SETTLE_S:
            continue
        out[i] = tuple(int(round(v)) for v in st[k])
    return out


def load_run(D, run):
    cfg = RUNS[run]
    d = np.load(D / 'july' / f'mm_{run}.npz')
    live = cfg['live']
    f = d[f'{live}_flash']
    base = d[f'{live}_base']
    dev = (base[:, None] - f.astype(np.float32)).astype(np.float32)
    dev[f == -32768] = 0.0
    pk = d['pkup'][:, 0]
    pkt = d['pkup'][:, 1]
    valid = pk > 1000
    if valid.sum() > 100:
        split = 0.5 * (np.percentile(pk[valid], 10) + np.percentile(pk[valid], 90))
        ded = valid & (pk > split)
        par = valid & ~ded
    else:
        ded = par = np.zeros(len(pk), bool)
    ts = np.array([wall_to_dt(w).timestamp() for w in d['wall']])
    hv = hv_table(D, cfg['dream']) if cfg['dream'] else None
    states = assign_states(ts, hv)
    return dict(d=d, dev=dev, pk=pk, pkt=pkt, valid=valid, ded=ded, par=par, ts=ts, states=states,
                mv=MV_PER_COUNT_JUL[live], fc=MV_PER_COUNT_JUL[live] * 1e-3 * 1e-9 / 50 * 1e15)


def aligned(dev, rows, pkt, nominal=None):
    out = np.zeros((len(rows), T_HI - T_LO), np.float32)
    for j, b in enumerate(rows):
        o = int(nominal if nominal is not None else pkt[b])
        a0, a1 = max(o + T_LO, 0), min(o + T_HI, dev.shape[1])
        out[j, a0 - (o + T_LO):a1 - (o + T_LO)] = dev[b, a0:a1]
    return out


def metrics(X, fc, pk=None):
    """X: aligned traces (n, T) in counts. Returns dict of shape/timing/fluctuation metrics."""
    t = np.arange(T_LO, T_HI)
    pre = (t >= -11000) & (t < -1850)
    mean = X.mean(0)
    c = np.polyfit(t[pre], mean[pre], 1)
    y = mean - np.polyval(c, t)
    sm = uniform_filter1d(y, 5)
    noise = sm[pre].std()
    win = (t >= -1800) & (t < 500)
    Q = y[win].sum() * fc * 1e-3
    res = dict(n=int(len(X)), Q_pC=float(Q))
    if Q > 0:
        pkv = sm[win].max()
        k30 = np.flatnonzero(win & (sm > 0.3 * pkv))
        if k30.size:
            k30 = k30[0]
            below = np.flatnonzero(sm[:k30] <= 3 * noise)
            res['t_onset'] = float(t[below[-1] + 1]) if below.size else None
            for fr in (0.1, 0.5):
                bb = np.flatnonzero(sm[:k30 + 1] <= fr * pkv)
                res[f't{int(fr * 100)}'] = float(t[bb[-1] + 1]) if bb.size else None
            above = np.flatnonzero(win & (sm > 0.5 * pkv))
            res['fall50'] = float(t[above[-1]])
        res['early_frac'] = float(y[(t >= -1750) & (t < -1450)].sum() * fc * 1e-3 / Q)
        res['tail_frac'] = float(y[(t >= 500) & (t < 3000)].sum() * fc * 1e-3 / Q)
        res['post_level_frac_per_us'] = float(y[(t >= 6000) & (t < 16000)].mean() * fc * 1e-3 * 1e3 / Q)
    # fluctuations
    def window(shift):
        bsel = (t >= -3000 + shift) & (t < -1800 + shift)
        b = np.median(X[:, bsel], axis=1)
        s = (t >= PULSE[0] + shift) & (t < PULSE[1] + shift)
        return (X[:, s] - b[:, None]).sum(1) * fc * 1e-3
    q = window(0)
    nz = window(NOISE_SHIFT)
    if pk is not None and np.ptp(pk) > 0:
        zc = pk - pk.mean()
        q_r = q - zc * (zc @ (q - q.mean())) / (zc @ zc)
    else:
        q_r = q
    var_sig = q_r.var(ddof=2) - nz.var(ddof=1)
    res.update(pulse_mean_pC=float(q.mean()), pulse_var=float(q_r.var(ddof=2)), noise_var=float(nz.var(ddof=1)),
               var_signal=float(var_sig))
    if q.mean() > 0:
        res['q_eff_pC'] = float(var_sig / q.mean())
        res['inv_N_eff'] = float(var_sig / q.mean() ** 2)
    res['mean_trace'] = y
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data')
    a = ap.parse_args()
    D = data_dir(a.data)
    FIG = fig_dir(D)
    out = {}
    traces = {}
    for run, cfg in RUNS.items():
        R = load_run(D, run)
        groups = {}
        if cfg['beam']:
            for b, s in enumerate(R['states']):
                if s is None or not R['valid'][b]:
                    continue
                cls = 'ded' if R['ded'][b] else 'par'
                groups.setdefault((s[0], s[1], cls), []).append(b)
            # bunches with no HV record (224302 before run_12): one group per class
            nos = [b for b, s in enumerate(R['states']) if s is None and R['valid'][b]]
            for cls, m in (('ded', R['ded']), ('par', R['par'])):
                rows = [b for b in nos if m[b]]
                if rows:
                    groups[('noHV', 'noHV', cls)] = rows
        else:
            groups[('off', 'off', 'all')] = list(range(len(R['pk'])))
        rr = []
        for key, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
            if len(rows) < 20:
                continue
            rows = np.array(rows)
            X = aligned(R['dev'], rows, R['pkt'], nominal=None if cfg['beam'] else 13341)
            mtr = metrics(X, R['fc'], R['pk'][rows] if cfg['beam'] else None)
            traces[(run,) + key] = mtr.pop('mean_trace')
            mtr.update(drift=key[0], resist=key[1], cls=key[2])
            rr.append(mtr)
            print(run, key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in mtr.items()
                             if k in ('n', 'Q_pC', 't_onset', 't10', 't50', 'fall50', 'early_frac', 'tail_frac',
                                      'q_eff_pC', 'inv_N_eff', 'var_signal', 'noise_var', 'post_level_frac_per_us')},
                  flush=True)
        out[str(run)] = dict(cfg=cfg, groups=rr, n_bunch=int(len(R['pk'])),
                             n_valid=int(R['valid'].sum()),
                             pkup_peak_t_median=float(np.nanmedian(R['pkt'][R['valid']])) if R['valid'].any() else None)

    # August, same metrics, for the comparison
    A = Aug(D)
    aug = []
    for i, p in enumerate(A.P):
        for cls in ('ded', 'par'):
            rows = np.flatnonzero(A.sel(i, cls) & A.valid)
            X = aligned(A.dev, rows, A.pk_t)
            mtr = metrics(X, FC_PER_COUNT_NS_AUG, A.pk[rows])
            traces[(224709, p['drift'], p['resist'], cls)] = mtr.pop('mean_trace')
            mtr.update(drift=p['drift'], resist=p['resist'], cls=cls, plateau=i)
            aug.append(mtr)
    out['224709_same_metrics'] = aug
    with open(RESULTS / 'july.json', 'w') as f:
        json.dump(out, f, indent=1, default=float)
    np.savez_compressed(D / 'cache' / 'july_traces.npz',
                        keys=np.array([str(k) for k in traces]), traces=np.array(list(traces.values())))

    # ---------------- figures -------------------------------------------------
    t = np.arange(T_LO, T_HI)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for key, y in traces.items():
        run = key[0]
        if run == 224325:
            continue
        Q = y[(t >= -1800) & (t < 500)].sum()
        if Q <= 0:
            continue
        if run == 224709 and not (key[1] == 700 and key[2] in (500, 530, 560) and key[3] == 'ded'):
            continue
        if run != 224709 and key[3] != 'ded':
            continue
        sm = uniform_filter1d(y / Q * 1e3, 10)
        col = {224709: 'k', 224327: 'C1', 224302: 'C0'}[run]
        lab = f'{run} {key[1]}/{key[2]}'
        ax[0].plot(t, sm, color=col, lw=.8, alpha=.8, label=lab)
        ax[1].plot(t, sm, color=col, lw=.8, alpha=.8)
    ax[0].set_xlim(-1850, 0)
    ax[1].set_xlim(-1850, 6000)
    ax[1].set_ylim(-0.3, 0.6)
    for a_ in ax:
        a_.set_xlabel('time after PKUP peak (ns)')
        a_.grid(alpha=.3)
    ax[0].set_ylabel('mean signal / charge in [-1.8, 0.5] us  (per mil per ns)')
    ax[0].legend(fontsize=6, ncol=2)
    ax[0].set_title('Normalised mean pulses: July (no target) vs August (black)')
    ax[1].set_title('Tail and return')
    fig.tight_layout()
    fig.savefig(FIG / 'july_shapes.png', dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for run, col, mk in ((224709, 'k', 'o'), (224327, 'C1', 's'), (224302, 'C0', '^')):
        G = aug if run == 224709 else out[str(run)]['groups']
        for cls, fill in (('ded', True), ('par', False)):
            g = [x for x in G if x['cls'] == cls and x.get('Q_pC', 0) > 5 and 'early_frac' in x]
            if not g:
                continue
            kw = dict(color=col, marker=mk, ls='none', mfc=col if fill else 'none', ms=5,
                      label=f'{run} {cls}')
            ax[0].plot([x['Q_pC'] for x in g], [x['early_frac'] for x in g], **kw)
            ax[1].plot([x['Q_pC'] for x in g], [x.get('t_onset') or np.nan for x in g], **kw)
            ax[2].plot([x['Q_pC'] for x in g], [x.get('inv_N_eff', np.nan) for x in g], **kw)
    for a_ in ax:
        a_.set_xscale('log')
        a_.set_xlabel('pulse charge (pC, into 50 ohm)')
        a_.grid(alpha=.3, which='both')
    ax[0].set_ylabel('early fraction [-1.75, -1.45] us')
    ax[1].set_ylabel('onset of the mean pulse (ns after PKUP)')
    ax[2].set_ylabel('1/N_eff = var/mean^2 (pulse window)')
    ax[2].set_yscale('log')
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / 'july_vs_august_metrics.png', dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    main()
