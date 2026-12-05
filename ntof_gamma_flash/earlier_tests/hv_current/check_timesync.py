#!/usr/bin/env python3
"""check_timesync.py -- verify the hv_monitor clock (local wall-clock strings) against the n_TOF bunch-intensity log (UTC).

The CAEN readback is a slow running average (the May/July n_TOF crate updates its imon every ~10-30 s in 1 nA steps),
so a 1-s lag profile is washed out.  Instead: in 60 s bins, correlate the resist current (minus its sub-run median)
with the logged protons per bin, for clock shifts of the pulse log from -2.5 h to +2.5 h in 20 s steps, over every
sub-run at a constant HV of the listed runs.  The correlation must peak near shift 0 (within a few tens of s) if the
local-time parsing (Europe/Paris, CET in Feb, CEST in May) is right; a time-zone error would put the peak at +-1 or 2 h.
Output: results/timesync_shift_scan.csv, figures/timesync_shift_scan.png."""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import earlier_lib as L

CASES = {'feb_beam': ['run_19', 'run_26', 'run_30', 'run_67', 'run_74', 'run_84', 'run_88', 'run_126', 'run_139', 'run_143'],
         'may_beam': ['run_12', 'run_19', 'run_20', 'run_35', 'run_47', 'run_60', 'run_61', 'run_63', 'run_70', 'run_71']}
SHIFTS = np.r_[-7200, -5400, -3600, -1800, np.arange(-300, 301, 10), 1800, 3600, 5400, 7200]
BIN = 60.
rows = []
os.makedirs(L.OUTFIG, exist_ok=True)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, (camp, runs) in zip(axs, CASES.items()):
    PT, PV, cov = L.load_pulses(camp)
    segs = []
    for run in runs:
        if not os.path.isdir(f'{L.HVROOT}/{camp}/{run}'): continue
        ch = L.det_channels(L.run_config(camp, run))
        for sub in L.subruns(camp, run):
            d = L.read_hv(f'{L.HVROOT}/{camp}/{run}/{sub}/hv_monitor.csv')
            for det, (rc, dc) in ch.items():
                k, kv = rc + ' imon', rc + ' vmon'
                if k not in d or d['t'].size < 120: continue
                v = d[kv]; vs = np.nanmedian(v)
                if vs < 100: continue
                m = np.isfinite(d[k]) & (np.abs(v - vs) < 1)
                if m.sum() < 120: continue
                t = d['t'][m]; i = d[k][m] - np.median(d[k][m])
                e = np.arange(t[0], t[-1], BIN)
                if e.size < 3: continue
                ib = np.histogram(t, e, weights=i)[0] / np.maximum(np.histogram(t, e)[0], 1)
                segs.append((e, ib / max(np.std(ib), 1e-6)))
    cc = []
    cum = np.r_[0, np.cumsum(PV)]
    for s in SHIFTS:
        X, Y = [], []
        for e, ib in segs:
            pb = np.diff(cum[np.searchsorted(PT + s, e)])
            X.append(ib); Y.append(pb - pb.mean())
        X = np.concatenate(X); Y = np.concatenate(Y)
        cc.append(float(np.corrcoef(X, Y)[0, 1]))
    cc = np.array(cc)
    for s, c in zip(SHIFTS, cc): rows.append(dict(campaign=camp, shift_s=s, corr=c))
    best = SHIFTS[np.nanargmax(cc)]
    print(camp, 'segments', len(segs), 'best shift %d s, corr %.3f; corr at 0: %.3f; at -3600: %.3f; at +3600: %.3f; at -7200: %.3f' % (
        best, np.nanmax(cc), cc[SHIFTS == 0][0], cc[SHIFTS == -3600][0], cc[SHIFTS == 3600][0], cc[SHIFTS == -7200][0]))
    ax.plot(SHIFTS / 3600, cc, '-o', ms=2, lw=1); ax.axvline(0, color='grey', ls=':')
    ax.set_title(f'{camp}: corr(resist current, logged protons), 60 s bins; best {best:+d} s', fontsize=9)
    ax.set_xlabel('shift applied to pulse log [h]'); ax.set_ylabel('Pearson r'); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f'{L.OUTFIG}/timesync_shift_scan.png', dpi=120)
pd.DataFrame(rows).to_csv(f'{L.RES}/timesync_shift_scan.csv', index=False)
