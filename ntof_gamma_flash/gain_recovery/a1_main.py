"""a1_main.py -- charge vs time since flash (population P0), the dedicated/parasitic comparison and the sag fit.

Writes (CSV in results/, figures in $FIG):
  results/q_vs_t_<arm>.csv     per time bin and pulse type: n tracks, median x, winsorised mean x, fraction x>1.5,
                               median n strips, fitted gain g (truncated-template MLE, x > 0.7) +- bootstrap, and
                               R = g_ded/g_par +- bootstrap
  results/sag_fit.json         R(t) = c - D exp(-t/tau) fits (c free and c = 1), per chamber, bootstrap
  fig_q_vs_t.png, fig_gain_ratio.png
    ../../.venv/bin/python a1_main.py [--nboot 300]
"""
import argparse, json, warnings
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as C, sagfit as S
warnings.filterwarnings('ignore')

ap = argparse.ArgumentParser(); ap.add_argument('--nboot', type=int, default=300); ap.add_argument('--tmin', type=float, default=8.0)
a = ap.parse_args()
d = pd.read_parquet(f'{C.SAG}/pop_norm.parquet', columns=['arm', 'sidx', 'pt', 'tb', 'lx', 'nx', 'ny'])
d['x'] = 10 ** d.lx
d['xw'] = np.minimum(d.x, 5.0)
d['hi'] = d.x > 1.5
d['ns'] = d.nx + d.ny
out = {}
def model(t, c, D, tau): return c - D * np.exp(-t / tau)
fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
fig2, ax2 = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for k, arm in enumerate(C.ARMS):
    s = d[d.arm == arm]
    cube = S.hist_cube(s)
    lg, err, boots, nab = S.gains_with_boot(cube, nboot=a.nboot)
    rows = []
    for t in range(15):
        for p in (0, 1):
            m = s[(s.tb == t) & (s.pt == p)]
            rows.append(dict(arm=arm, t_lo=C.T_EDGES[t], t_hi=C.T_EDGES[t + 1], t_mid=C.T_MID[t], pt='ded' if p else 'par',
                             n=len(m), n_above_cut=int(nab[t, p]), median_x=m.x.median(), mean_x_wins5=m.xw.mean(),
                             frac_x_gt_1p5=m.hi.mean(), median_nstrips=m.ns.median(),
                             g=10 ** lg[t, p], g_err=10 ** lg[t, p] * np.log(10) * err[t, p]))
    tab = pd.DataFrame(rows)
    R = 10 ** (boots[:, :, 1] - boots[:, :, 0]); R0 = 10 ** (lg[:, 1] - lg[:, 0])
    Re = np.nanstd(R, axis=0)
    tab['R_ded_over_par'] = np.repeat(R0, 2); tab['R_err'] = np.repeat(Re, 2)
    tab.to_csv(f'{C.RES}/q_vs_t_{arm}.csv', index=False)
    # --- sag fit on R(t), t >= tmin
    sel = C.T_MID >= a.tmin
    def fit(Rv, free_c):
        try:
            if free_c:
                p, _ = curve_fit(model, C.T_MID[sel], Rv[sel], p0=[0.98, 0.05, 15.0], sigma=np.maximum(Re[sel], 0.002),
                                 bounds=([0.9, 0, 2], [1.1, 1.0, 400]))
            else:
                f = lambda t, D, tau: model(t, 1.0, D, tau)
                q, _ = curve_fit(f, C.T_MID[sel], Rv[sel], p0=[0.05, 15.0], sigma=np.maximum(Re[sel], 0.002), bounds=([0, 2], [1.0, 400]))
                p = [1.0, q[0], q[1]]
            return p
        except Exception:
            return [np.nan] * 3
    res = {}
    for free_c in (True, False):
        p0 = fit(R0, free_c)
        pb = np.array([fit(R[i], free_c) for i in range(len(R))])
        res['free_c' if free_c else 'c=1'] = dict(c=p0[0], D=p0[1], tau_ms=p0[2],
            c_err=np.nanstd(pb[:, 0]), D_err=np.nanstd(pb[:, 1]), tau_err=np.nanstd(pb[:, 2]),
            D_16_84=list(np.nanpercentile(pb[:, 1], [16, 84])), tau_16_84=list(np.nanpercentile(pb[:, 2], [16, 84])),
            R_at_1ms=float(model(1.0, *p0)))
    out[arm] = res
    # --- figures
    for p, col in ((0, 'C0'), (1, 'C3')):
        r = tab[tab.pt == ('ded' if p else 'par')]
        ax[0, k].plot(r.t_mid, r.median_x, 'o-', c=col, label=['parasitic', 'dedicated'][p])
        ax[1, k].errorbar(r.t_mid, r.g, r.g_err, fmt='o-', c=col)
    ax[0, k].set_title(f'chamber {arm}'); ax[0, k].set_xscale('log'); ax[0, k].set_ylabel('median q/q_ref (all tracks)')
    ax[1, k].set_ylabel('fitted gain, tracks x>0.7'); ax[1, k].set_xlabel('t since flash [ms]'); ax[1, k].axhline(1, c='gray', lw=.5)
    ax[1, k].set_ylim(0.85, 1.35)
    ax2[k].errorbar(C.T_MID, R0, Re, fmt='ko')
    tt = np.geomspace(1, 76, 100)
    ax2[k].plot(tt, model(tt, *[res['free_c']['c'], res['free_c']['D'], res['free_c']['tau_ms']]), 'r-', label='c free')
    ax2[k].plot(tt, model(tt, 1, res['c=1']['D'], res['c=1']['tau_ms']), 'b--', label='c = 1')
    ax2[k].plot(tt, 1 - 0.045 * np.exp(-tt / 17.0), 'g:', label='board model (4.5 % x e^-t/17 ms)')
    ax2[k].axvline(a.tmin, c='gray', lw=.5); ax2[k].set_xscale('log'); ax2[k].set_title(f'chamber {arm}'); ax2[k].set_xlabel('t since flash [ms]')
    ax2[k].set_ylim(0.9, 1.05)
ax[0, 0].legend(); ax2[0].set_ylabel('R = gain(dedicated) / gain(parasitic)'); ax2[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f'{C.FIG}/fig_q_vs_t.png', dpi=110)
fig2.tight_layout(); fig2.savefig(f'{C.FIG}/fig_gain_ratio.png', dpi=110)
json.dump(out, open(f'{C.RES}/sag_fit.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
