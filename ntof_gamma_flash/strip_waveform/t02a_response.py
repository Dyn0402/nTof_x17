#!/usr/bin/env python3
"""Part 2a: the single-deposit response h(t) of strip 32, measured on run 224709.

Isolated pulses after the flash (15-29.5 us in the un-suppressed block, i.e. 2-16 us
after the flash) are single localised ionisation deposits (neutron recoils). Their
average shape is the impulse response of (drift-diffusion of one cluster) x
(avalanche + ion motion) x (cable, termination, coupling). It is the kernel the
forward model of the flash is convolved with.

Selection: local maximum of the 9-ns boxcar above 20 mV (260 counts, ~40 sigma of
the smoothed noise), the largest sample within [-400, +1500] ns of it, and nothing
else above 15 % of it in [-400, -40] and [+150, +1500] ns. Baseline = median of
[-400, -100] ns.

Writes results/response_h.npz (t, h normalised to unit area, the stack), a JSON
summary and figure response_h.png.

usage: t02a_response.py [--data DIR]
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

from common import Aug, data_dir, fig_dir, RESULTS, MV_PER_COUNT_AUG, FC_PER_COUNT_NS_AUG

PRE, POST = 400, 1500
THR_MV = 20.0


def find_isolated(dev, rows, lo=15000, hi=29500, thr_mv=THR_MV):
    X = uniform_filter1d(dev, 9, axis=1)
    thr = thr_mv / MV_PER_COUNT_AUG
    out = []
    for b in rows:
        x = X[b]
        seg = x[lo:hi]
        c = np.flatnonzero((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]) & (seg[1:-1] > thr)) + 1 + lo
        for k in c:
            if k - PRE < 0 or k + POST > x.size:
                continue
            w = x[k - PRE:k + POST]
            pk = x[k]
            if w.max() > pk:
                continue
            base = np.median(dev[b, k - PRE:k - 100])
            ww = w - base
            if ww[:PRE - 40].max() > 0.15 * pk or ww[PRE + 150:].max() > 0.15 * pk:
                continue
            out.append((b, k, pk - base, dev[b, k - PRE:k + POST] - base))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data')
    a = ap.parse_args()
    D = data_dir(a.data)
    FIG = fig_dir(D)
    A = Aug(D)
    rows = np.flatnonzero(A.plat >= 0)
    # remove the smooth flash tail on which the pulses sit: subtract the mean
    # trace of the bunch's own (plateau, class), smoothed over 200 ns
    dev = A.dev.copy()
    for i in range(len(A.P)):
        for cls in ('ded', 'par'):
            m = A.sel(i, cls)
            if m.sum():
                dev[m] -= uniform_filter1d(A.dev[m].mean(0), 200)[None, :]
    recs = find_isolated(dev, rows)
    amp = np.array([r[2] for r in recs])
    W = np.array([r[3] for r in recs])
    t = np.arange(-PRE, POST)
    # align on the 50 % leading-edge crossing (sub-sample), then average
    al = []
    for w, p in zip(W, amp):
        k = np.flatnonzero(w[:PRE + 1] < 0.5 * p)
        k = k[-1] if k.size else PRE - 5
        frac = (0.5 * p - w[k]) / (w[k + 1] - w[k]) if w[k + 1] != w[k] else 0
        shift = (k + frac) - (PRE - 8)
        al.append(np.interp(t + shift, t, w))
    al = np.array(al)
    norm = al / amp[:, None]
    mean_n = norm.mean(0)
    area_ns = float(mean_n[PRE - 50:PRE + 300].sum())
    h = mean_n[PRE - 50:PRE + 300] / area_ns
    th = np.arange(-50, 300)
    # long-time behaviour: amplitude-weighted stack (sum of raw / sum of amplitude)
    stack = al.sum(0) / amp.sum()
    q_fc = al[:, PRE - 50:PRE + 300].sum(1) * FC_PER_COUNT_NS_AUG
    lv = dict(
        n_pulses=int(len(amp)),
        amp_mV=dict(p10=float(np.percentile(amp, 10) * MV_PER_COUNT_AUG),
                    p50=float(np.median(amp) * MV_PER_COUNT_AUG),
                    p90=float(np.percentile(amp, 90) * MV_PER_COUNT_AUG)),
        charge_pC=dict(p10=float(np.percentile(q_fc, 10) / 1e3), p50=float(np.median(q_fc) / 1e3),
                       p90=float(np.percentile(q_fc, 90) / 1e3)),
        area_over_peak_ns=area_ns,
        fwhm_ns=float((mean_n > 0.5).sum()),
        rise_10_90_ns=float(np.argmax(mean_n > 0.9) - np.argmax(mean_n > 0.1)),
        undershoot_min=float(mean_n[PRE:PRE + 300].min()),
        undershoot_at_ns=int(np.argmin(mean_n[PRE:PRE + 300])),
        area_fraction_after_100ns=float(mean_n[PRE + 100:PRE + 300].sum() / mean_n[PRE - 50:PRE + 300].sum()),
        late_area_fraction_300_1500ns=float(stack[PRE + 300:].sum() / stack[PRE - 50:PRE + 300].sum()),
        late_mean_level_300_1500ns=float(stack[PRE + 300:].mean()),
        late_level_sem=float(norm[:, PRE + 300:].mean(1).std() / np.sqrt(len(norm))),
    )
    # dependence on the amplification voltage (ion transit time scales with the gap field)
    res_v = np.array([A.P[A.plat[r[0]]]['resist'] for r in recs])
    byv = {}
    for lo_, hi_ in ((500, 535), (535, 555), (555, 571)):
        m = (res_v >= lo_) & (res_v < hi_)
        if m.sum() >= 10:
            mn = norm[m].mean(0)
            byv[f'{lo_}-{hi_ - 1}'] = dict(n=int(m.sum()), fwhm_ns=float((mn > 0.5).sum()),
                                          area_over_peak_ns=float(mn[PRE - 50:PRE + 300].sum()))
    lv['by_resist_V'] = byv
    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / 'response_h.npz', t=th, h=h, t_long=t, stack=stack, mean_norm=mean_n)
    with open(RESULTS / 'response_h.json', 'w') as f:
        json.dump(lv, f, indent=1)
    print(json.dumps(lv, indent=1))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for w in norm[:40]:
        ax[0].plot(t, w, color='grey', lw=.4, alpha=.5)
    ax[0].plot(t, mean_n, 'k', lw=1.5, label=f'mean of {len(norm)} isolated pulses')
    ax[0].set_xlim(-60, 250)
    ax[0].set_xlabel('time (ns)')
    ax[0].set_ylabel('signal / peak')
    ax[0].set_title('Single-deposit response, strip 32 (224709, 2-16 us after the flash)')
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3)
    sm = uniform_filter1d(stack, 50)
    ax[1].plot(t, sm, 'k', lw=1)
    ax[1].axhline(0, color='grey', lw=.6)
    ax[1].set_ylim(-0.03, 0.06)
    ax[1].set_xlabel('time (ns)')
    ax[1].set_ylabel('amplitude-weighted stack / peak (50 ns boxcar)')
    ax[1].set_title('Long-time behaviour: no tail, no visible return')
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / 'response_h.png', dpi=130)


if __name__ == '__main__':
    main()
