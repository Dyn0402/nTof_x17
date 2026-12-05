#!/usr/bin/env python3
"""may_kernel_fit.py -- deconvolved readback response of the May chambers (Det-3 on 5:0, Det-4 on 5:1 of the n_TOF
crate) to one beam pulse, lags -10..60 s, on the usable sub-runs of 13-17 May (one free baseline per sub-run; same fit
as kernel_fit.py).  The normalised lags 0..6 (Det-3) and -1..10 (Det-4) are the May matched-filter templates in
reduce_earlier.py.  Prints h_k [nC per 1e12 p per lag] and partial sums.  (Run after a first reduce_earlier.py pass.)"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import earlier_lib as L, kernel_fit as K
K.K = np.arange(-10, 61)

a = pd.read_csv(f'{L.RES}/flash_charge_earlier_subruns.csv').fillna({'flags': ''})
PT, PV, cov = L.load_pulses('may_beam')
for det in ('mx17_3', 'mx17_4'):
    s = a[(a.campaign == 'may_beam') & (a.det == det) & (a.pulse_rate_hz > 0.05) & (a.n_pulses >= 30)
          & ~a['flags'].str.contains('beam_off|hv_ramp|hv_off|no_beam_log') & (a.date >= '2026-05-13') & (a.date < '2026-05-18')]
    if det == 'mx17_3': s = s[s.imon_sd_ua < 0.02]          # Det-3: drop sub-runs dominated by discharges
    blocks = []
    for _, r in s.iterrows():
        d = L.read_hv(f'{L.HVROOT}/may_beam/{r.run}/{r.subrun}/hv_monitor.csv')
        rc = L.det_channels(L.run_config('may_beam', r.run))[det][0]
        m = np.isfinite(d[rc + ' imon']) & (np.abs(d[rc + ' vmon'] - r.resist_v) < 1)
        if m.sum() < 60: continue
        blocks.append(K.design(d['t'][m], d[rc + ' imon'][m], PT, PV))
    h, eh, cv = K.fit(blocks)
    print(det, len(blocks), 'sub-runs:', ' '.join('%d:%.2f(%.2f)' % (k, x * 1e3, e * 1e3) for k, x, e in zip(K.K, h, eh) if -3 <= k <= 12))
    for lo, hi in [(-10, -1), (0, 5), (6, 15), (16, 30), (31, 60)]:
        mm = (K.K >= lo) & (K.K <= hi)
        print('   sum %d..%d s: %.2f +- %.2f nC per 1e12 p' % (lo, hi, h[mm].sum() * 1e3, np.sqrt(cv[np.ix_(mm, mm)].sum()) * 1e3))
