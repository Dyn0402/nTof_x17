#!/usr/bin/env python3
"""extra_checks.py -- (1) beam-rate dependence of Q per proton at the production point; (2) per-configuration median pulse rate
and pulse intensity (matching table); writes results/rate_dependence.csv, results/config_rates.csv, rate figure."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_lib as L
import matplotlib.pyplot as plt
R = os.path.join(L.HERE, 'results')
p = pd.read_csv(os.path.join(R, 'timeline_production_subruns.csv'))
p['lq'] = np.log(p.q_per_1e12p_nc)
rows = []
fig, axs = plt.subplots(1, 4, figsize=(14, 3.4))
for ax, (d, g) in zip(axs, p[p.n_pulses >= 40].groupby('det')):
    c = np.polyfit(g.pulse_rate_hz, g.lq, 1)
    res = g.lq - np.polyval(c, g.pulse_rate_hz)
    n = len(g); se = np.std(res, ddof=2) / np.sqrt(n) / np.std(g.pulse_rate_hz)
    rows.append(dict(det=d, n=n, dlnQ_per_Hz=c[0], err=se, lnQ_ratio_0p1_vs_0p3Hz=-0.2 * c[0], rate_rms=float(np.std(g.pulse_rate_hz))))
    ax.plot(g.pulse_rate_hz, g.q_per_1e12p_nc, '.', ms=3, alpha=.6)
    xx = np.linspace(0.08, 0.4, 20); ax.plot(xx, np.exp(np.polyval(c, xx)), 'r-')
    ax.set_title(f'chamber {d}: slope {c[0]:.2f} +- {se:.2f} /Hz', fontsize=9); ax.set_xlabel('beam pulse rate in sub-run [Hz]'); ax.grid(alpha=.3)
axs[0].set_ylabel('Q per 1e12 p [nC]'); fig.tight_layout(); fig.savefig(os.path.join(L.FIG, 'rate_dependence_production.png'), dpi=130)
pd.DataFrame(rows).to_csv(os.path.join(R, 'rate_dependence.csv'), index=False); print(pd.DataFrame(rows).round(3))
a = L.load()
import make_comparisons_cfgs as M
rows = []
for dct in (M.COMPS, M.CTRL):
    for key, spec in dct.items():
        for l, rr in spec['cfgs'].items():
            s = a[a.run.isin([f'run_{r}' for r in rr]) & a.usable & (a.pulse_rate_hz > 0.02) & ((a.drift_v - spec['drift']).abs() < 30)]
            rows.append(dict(comparison=key, cfg=l, n_usable=len(s), rate_median_hz=s.pulse_rate_hz.median(), Mp_per_pulse_median=s.mean_e10_per_pulse.median() / 100,
                             protons_per_s_median_1e12=(s.pulse_rate_hz * s.mean_e10_per_pulse / 100).median(), first=s.date.min(), last=s.date.max()))
cr = pd.DataFrame(rows); cr.to_csv(os.path.join(R, 'config_rates.csv'), index=False)
print(cr[~cr.comparison.str.startswith('ctl')].round(3).to_string())
