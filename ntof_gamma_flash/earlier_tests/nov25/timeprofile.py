#!/usr/bin/env python
"""timeprofile.py -- Q3: time structure of the flash pulse at 60 / 40 / 20 ns sampling, against a single deposit.

    ../../../.venv/bin/python timeprofile.py 14 15 17 18 19 20 21 30 31 32 33 49 ... 80 84

For each run, from the decoded ROOT files (cube) and the event classes of analyze_runs.classify:
  - the mean pulse of channel-events that never reach the rail and whose peak is above 60 ADC (so the shape is
    not clipped), per board/view group, averaged on the run's fixed time grid (time from the trigger);
  - the same for all channel-events (clipped), for comparison;
  - its moments: the 2 % edge t0 (first sample above 2 % of the peak, linear interpolation), the time of the
    peak after t0, the FWHM, the centroid <t> - t0 and the RMS over [t0 - 0.1 us, t0 + 3 us].
The DREAM single-deposit response h(t) is the MX17_Geant shaper model for the run's register 1 (76 ns or 180 ns
peaking, 50 us CSA), sampled on the same grid with a uniform random sampling phase (the flash is not locked to the
DREAM sampling clock). Because centroids and variances add under convolution, the mean arrival time of the charge
after its own 2 % edge is <t>_pulse - <t>_h, and its RMS spread is sqrt(var_pulse - var_h).
Writes results/timeprofile.csv and out/timeprofile/run_<N>.png, out/timeprofile/overview.png.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nov_io as io  # noqa: E402
from analyze_runs import classify, load  # noqa: E402

sys.path.insert(0, os.path.expanduser('~/PycharmProjects/MX17_Geant'))
from response.dream.shaper import DreamShaper  # noqa: E402

PEAK_MIN = 60.0


def shaper_h(reg1, dt):
    sh = DreamShaper(reg1=reg1 & 0xFFFF, reg1_hi=reg1 >> 16, reg6=0xFFFF, pzc_residual=0.0, dt_ns=1.0,
                     t_max_ns=20000.0)
    h = sh.h / sh.h.max()
    # average over a uniform sampling phase: smooth with a dt-wide boxcar, then sample
    k = int(round(dt))
    hb = np.convolve(h, np.ones(k) / k, mode='full')[:len(h)]
    return np.arange(len(hb)), hb


def moments(t, w, t0=None):
    """t in ns, w mean pulse (baseline 0). Returns dict of edge, peak time, fwhm, centroid, rms."""
    pk = w.max()
    ip = int(np.argmax(w))
    if t0 is None:
        i = ip
        while i > 0 and w[i - 1] > 0.02 * pk:
            i -= 1
        # interpolate the 2 % crossing between i-1 and i
        if i > 0:
            f = (0.02 * pk - w[i - 1]) / max(w[i] - w[i - 1], 1e-9)
            t0 = t[i - 1] + f * (t[i] - t[i - 1])
        else:
            t0 = t[0]
    above = np.where(w > 0.5 * pk)[0]
    fwhm = (above[-1] - above[0] + 1) * (t[1] - t[0]) if len(above) else np.nan
    sel = (t >= t0 - 100) & (t <= t0 + 3000)
    ww = np.clip(w[sel], 0, None)
    tt = t[sel]
    c = (ww * tt).sum() / ww.sum()
    var = (ww * (tt - c) ** 2).sum() / ww.sum()
    late = ww[tt > t0 + 1000].sum() / ww.sum()
    return dict(t0=t0, tpk=t[ip] - t0, fwhm=fwhm, centroid=c - t0, rms=np.sqrt(var), late1us=late)


def run_profile(run):
    rt = io.runtable()
    dt = float(rt.loc[run, 'dt_ns'])
    reg1 = int(rt.loc[run, 'dream1_feu5'], 16)
    d = load(run)
    cls, tot, _ = classify(d, run, plot=False)
    flash_ids = set(zip(d['fileidx'][cls != 'none'].tolist(), d['eventId'][cls != 'none'].tolist()))
    sums = {g: 0 for g in io.GROUPS}
    cnts = {g: 0 for g in io.GROUPS}
    sums_all = {g: 0 for g in io.GROUPS}
    n_all = 0
    for f in io.fdf_files(run, 5):
        fi = io.file_index(f)
        r = io.load_root(io.decode(f))
        if r is None:
            continue
        cube, eid, ts, good = r
        sel = np.array([(fi, e) in flash_ids for e in eid])
        if not sel.any():
            continue
        c = cube[sel].astype(np.float32)
        t_on = int(d['t_on'])
        if t_on >= 9:
            base = np.median(c[:, :, :t_on - 1], axis=2, keepdims=True)
        else:
            base = np.median(c[:, :, int(0.85 * c.shape[2]):], axis=2, keepdims=True)
        s = c - base
        ok = (cube[sel].max(axis=2) < 4090) & (s.max(axis=2) > PEAK_MIN)
        for g in io.GROUPS:
            ch = io.group_channels(g)
            m = ok[:, ch]
            sums[g] = sums[g] + (s[:, ch] * m[:, :, None]).sum(axis=(0, 1))
            cnts[g] += m.sum()
            sums_all[g] = sums_all[g] + s[:, ch].sum(axis=(0, 1))
        n_all += sel.sum()
    ns = len(next(iter(sums_all.values())))
    t = np.arange(ns) * dt
    th, h = shaper_h(reg1, dt)
    mh = moments(th.astype(float), h)
    rows, curves = [], {}
    for g in io.GROUPS:
        for kind, w, n in (('unrailed', sums[g] / max(cnts[g], 1), cnts[g]),
                           ('all', sums_all[g] / (n_all * len(io.group_channels(g))), n_all)):
            if n == 0 or not np.isfinite(w).all() or w.max() <= 0:
                continue
            m = moments(t, w)
            rows.append(dict(run=run, dt=dt, peaking=int(rt.loc[run, 'peaking_ns']), group=g, kind=kind,
                             n=int(n), peak_adc=w.max(), **m,
                             h_tpk=mh['tpk'], h_fwhm=mh['fwhm'], h_centroid=mh['centroid'], h_rms=mh['rms'],
                             arrival_mean_ns=m['centroid'] - mh['centroid'],
                             arrival_rms_ns=np.sqrt(max(m['rms'] ** 2 - mh['rms'] ** 2, 0))))
            curves[(g, kind)] = (t - m['t0'], w / w.max())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for (g, kind), (tt, w) in curves.items():
        if kind == 'unrailed':
            ax[0].plot(tt, w, lw=0.9, label=g)
            ax[1].semilogy(tt, np.clip(w, 1e-3, None), lw=0.9, label=g)
    ax[0].plot(th - mh['t0'], h, 'k--', lw=1, label=f'DREAM single deposit ({int(rt.loc[run, "peaking_ns"])} ns)')
    ax[1].semilogy(th - mh['t0'], np.clip(h, 1e-3, None), 'k--', lw=1)
    for a in ax:
        a.set_xlim(-200, 3000)
        a.set_xlabel('time after the 2 % edge (ns)')
        a.legend(fontsize=7)
    ax[0].set_ylabel('mean pulse, unrailed channel-events (norm.)')
    ax[0].set_title(f'run {run}: {dt:.0f} ns sampling', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(io.out_dir('timeprofile'), f'run_{run}.png'), dpi=110)
    plt.close(fig)
    return rows, curves, (th - mh['t0'], h)


def main():
    runs = [int(a) for a in sys.argv[1:]]
    path = os.path.join(io.results_dir(), 'timeprofile.csv')
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    rows = []
    for r in runs:
        rr, _, _ = run_profile(r)
        rows += rr
    new = pd.DataFrame(rows)
    df = pd.concat([old[~old.run.isin(runs)] if len(old) else old, new]).sort_values(['run', 'group', 'kind'])
    df.to_csv(path, index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 400):
        print(new[new.kind == 'unrailed'].round(1).to_string())


if __name__ == '__main__':
    main()
