#!/usr/bin/env python
"""singles.py -- measured single-deposit DREAM pulse: isolated pulses well after the flash.

    ../../../.venv/bin/python singles.py 84 22 ...

In each flash event, a channel waveform is taken if, between t_on + 3 us and the end of the window minus 1 us,
it has exactly one excursion above 80 ADC, its peak is 100-3000 ADC (no rail), and the 1 us before the
excursion is flat (|wf| < 40 ADC). The pulse is aligned on its 50 % leading edge (linear interpolation onto a
2 ns grid) and normalised to its peak. These are single late deposits (neutron recoils and other particles,
0.5-1 MeV neutrons at ~3-9 us after the flash). Their mean shape includes the drift-time spread of one track,
so it is the right "single deposit" to compare the flash with (the shaper model alone has no drift).
Writes results/singles_<run>.npz (t, mean per group, count) and results/singles.csv (FWHM, 10-90 % rise,
time from 2 % to peak, per group).
"""
import os
import sys

import numpy as np
import pandas as pd

import nov_io as io
from analyze_runs import classify, load

THR = 80.0


def collect(run, max_files=4):
    d = load(run)
    cls, tot, _ = classify(d, run, plot=False)
    dt = float(d['dt'])
    t_on = int(d['t_on'])
    grid = np.arange(-600, 2400, 2.0)
    acc = {g: [] for g in io.GROUPS}
    flash = set(zip(d['fileidx'][cls != 'none'].tolist(), d['eventId'][cls != 'none'].tolist()))
    for f in io.fdf_files(run, 5)[:max_files]:
        fi = io.file_index(f)
        r = io.load_root(io.decode(f))
        if r is None:
            continue
        cube, eid, ts, good = r
        sel = np.array([(fi, e) in flash for e in eid])
        c = cube[sel].astype(np.float32)
        ns = c.shape[2]
        if t_on >= 9:
            base = np.median(c[:, :, :t_on - 1], axis=2, keepdims=True)
        else:
            base = np.median(c[:, :, int(0.85 * ns):], axis=2, keepdims=True)
        s = c - base
        a0 = t_on + int(3000 / dt)
        a1 = ns - int(1000 / dt)
        pre = int(1000 / dt)
        for g in io.GROUPS:
            for ch in io.group_channels(g):
                w = s[:, ch, :]
                seg = w[:, a0:a1]
                above = seg > THR
                nup = (np.diff(above.astype(int), axis=1) == 1).sum(axis=1) + above[:, 0]
                pk = seg.max(axis=1)
                cand = np.where((nup == 1) & (pk > 100) & (pk < 3000))[0]
                for e in cand:
                    i = a0 + int(np.argmax(seg[e] > THR))
                    if i - pre < t_on + int(1500 / dt) or np.abs(w[e, i - pre:i - 1]).max() > 40:
                        continue
                    ip = i + int(np.argmax(w[e, i:i + int(800 / dt)]))
                    p = w[e, ip]
                    j = ip
                    while j > 0 and w[e, j - 1] > 0.5 * p:
                        j -= 1
                    tl = (j - 1 + (0.5 * p - w[e, j - 1]) / max(w[e, j] - w[e, j - 1], 1e-6)) * dt
                    tt = np.arange(ns) * dt - tl
                    acc[g].append(np.interp(grid, tt, w[e] / p, left=np.nan, right=np.nan))
    out = {}
    for g in io.GROUPS:
        if acc[g]:
            a = np.array(acc[g])
            out[g] = (np.nanmean(a, axis=0), len(a))
    return grid, out, dt


def shape_stats(t, w):
    pk = np.nanmax(w)
    ip = int(np.nanargmax(w))
    above = np.where(w > 0.5 * pk)[0]
    i2 = ip
    while i2 > 0 and w[i2 - 1] > 0.02 * pk:
        i2 -= 1
    i10 = ip
    while i10 > 0 and w[i10 - 1] > 0.1 * pk:
        i10 -= 1
    i90 = ip
    while i90 > 0 and w[i90 - 1] > 0.9 * pk:
        i90 -= 1
    return dict(fwhm=t[above[-1]] - t[above[0]], rise10_90=t[i90] - t[i10], t2_to_peak=t[ip] - t[i2])


def main():
    rows = []
    for run in [int(a) for a in sys.argv[1:]]:
        t, out, dt = collect(run)
        np.savez(os.path.join(io.results_dir(), f'singles_{run}.npz'), t=t,
                 **{g: v[0] for g, v in out.items()}, **{g + '_n': v[1] for g, v in out.items()})
        for g, (w, n) in out.items():
            rows.append(dict(run=run, dt=dt, group=g, n=n, **shape_stats(t, w)))
    df = pd.DataFrame(rows)
    p = os.path.join(io.results_dir(), 'singles.csv')
    if os.path.exists(p):
        old = pd.read_csv(p)
        df = pd.concat([old[~old.run.isin(df.run)], df])
    df.to_csv(p, index=False)
    print(df.round(1).to_string())


if __name__ == '__main__':
    main()
