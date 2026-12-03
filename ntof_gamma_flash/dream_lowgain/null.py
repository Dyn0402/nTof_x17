"""null.py -- deliverable 6 and the null-based bound on the gain-1 charge.

1. background_0V (run_5, run_4; 3 July, Ar/CO2 70/30, every HV at 0 V, beam on): per FEU and beam
   class, the mean waveform over live connectors, its extreme values, its integrated area over
   0.24-3 us, the railed fractions, and the same for triggers with no n_TOF pulse.
2. Shape comparison with the run_6 low-voltage template (mean of resistdrop270-300).
3. Template fit: W(t) = a * Null(t) + b * U(t), with U the unit-area charge-signal shape measured
   in run_6 (resistdrop120 minus the pickup template, normalised to unit area over 0.24-3 us).
   b is the charge-signal area hidden in W. Fitted to the run_6 low-voltage template with the
   run_5 null as Null; the same fit of run_4 against run_5 (no charge in either) measures how much
   "charge" the day-to-day change of the pickup shape fakes. 0.24-6 us.

    ../../.venv/bin/python null.py
Outputs: results/null_summary.json, out/.../null_*.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dl_io as io  # noqa: E402
from scan_table import cache, channel_mask  # noqa: E402

PICKUP_DROPS = (270, 280, 290, 300)
S0, S1, SF = 12, 150, 300


def live(feu, mask):
    g = mask[feu].reshape(8, 64)
    return [k for k in range(8) if g[k].mean() > 0.5]


def cw(run, sub, feu, cls, ev, cons):
    d = cache(run, sub, feu)
    e = ev[(ev.run == run) & (ev['sub'] == sub)].sort_values('i')
    sel = (e['cls'] == cls).to_numpy()
    if sel.sum() == 0:
        return None, 0, None
    w = d['evwf_con'][sel][:, cons, :].mean(1)
    return w.mean(0), int(sel.sum()), d


def main():
    ev = pd.read_csv(os.path.join(io.results_dir(), 'event_classes.csv'))
    mask = channel_mask()
    cv = json.load(open(os.path.join(io.results_dir(), 'gain_fits.json')))['conv_area_per_fC']['600fC']
    fmap = io.feu_table()
    t = np.arange(io.NS) * io.DT_NS / 1000
    out = {'conv_area_per_fC_600': cv}
    fig, axs = plt.subplots(4, 2, figsize=(15, 13))
    for k, (feu, (arm, view)) in enumerate(sorted(fmap.items(), key=lambda kv: kv[1])):
        cons = live(feu, mask)
        r = {'live_connectors': [c + 1 for c in cons]}
        x = axs[k // 2, k % 2]
        for run in ('run_5', 'run_4'):
            for c in ('ded', 'par', 'none'):
                w, n, d = cw(run, 'background_0V', feu, c, ev, cons)
                if w is None:
                    continue
                e = ev[(ev.run == run) & (ev['sub'] == 'background_0V')].sort_values('i')
                sel = (e['cls'] == c).to_numpy()
                g = mask[feu]
                r[f'{run}_{c}'] = dict(n=n, wf_max=float(w[S0:S1].max()), wf_min=float(w[S0:S1].min()),
                                       t_max_us=float(t[S0 + np.argmax(w[S0:S1])]),
                                       area_0p24_3us=float(w[S0:S1].sum()), area_fC=float(w[S0:S1].sum() / cv),
                                       area_0p24_6us=float(w[S0:SF].sum()),
                                       rail_hi=float((d['rmax_win'][sel][:, g] >= 4090).mean()),
                                       rail_lo=float((d['rmin_win'][sel][:, g] <= 5).mean()),
                                       late_rms_3_8us=float(w[S1:].std()))
                if c != 'none' or run == 'run_5':
                    x.plot(t, w, lw=0.9, ls='-' if run == 'run_5' else ':',
                           label=f'{run} null {c} (n={n})')
        for c, col in (('ded', 'k'), ('par', '0.5')):
            ws = [cw('run_6', f'scan_drift800_resistdrop{dd}', feu, c, ev, cons)[0] for dd in PICKUP_DROPS]
            W = np.mean(ws, 0)
            x.plot(t, W, color=col, lw=1.4, label=f'run_6 225-265 V template {c}')
            r[f'run6_lowV_{c}'] = dict(wf_max=float(W[S0:S1].max()), wf_min=float(W[S0:S1].min()),
                                      area_0p24_3us=float(W[S0:S1].sum()), area_fC=float(W[S0:S1].sum() / cv),
                                      subrun_scatter_area=float(np.std([w[S0:S1].sum() for w in ws], ddof=1)))
            # template fit
            N5 = cw('run_5', 'background_0V', feu, c, ev, cons)[0]
            N4 = cw('run_4', 'background_0V', feu, c, ev, cons)[0]
            hi = cw('run_6', 'scan_drift800_resistdrop120', feu, c, ev, cons)[0]
            U = hi - W
            U = U / U[S0:S1].sum()
            sl = slice(S0, SF)

            def tfit(Y, N):
                A = np.vstack([N[sl], U[sl]]).T
                coef, *_ = np.linalg.lstsq(A, Y[sl], rcond=None)
                resid = Y[sl] - A @ coef
                return float(coef[0]), float(coef[1]), float(resid.std())
            if N5 is not None:
                a, b, rr = tfit(W, N5)
                r[f'tfit_run6lowV_vs_run5_{c}'] = dict(a=a, b_area=b, b_fC=b / cv, resid_rms=rr)
            if N5 is not None and N4 is not None:
                a, b, rr = tfit(N4, N5)
                r[f'tfit_run4_vs_run5_{c}'] = dict(a=a, b_area=b, b_fC=b / cv, resid_rms=rr)
                a, b, rr = tfit(N5, N4)
                r[f'tfit_run5_vs_run4_{c}'] = dict(a=a, b_area=b, b_fC=b / cv, resid_rms=rr)
        x.set_xlim(0, 8)
        x.set_title(f'FEU {feu} = {arm} {view}: mean over live connectors')
        x.grid(alpha=.3)
        x.legend(fontsize=6, ncol=2)
        out[f'{arm}{view}'] = r
    plt.tight_layout()
    p = os.path.join(io.out_root(), 'null_vs_lowV.png')
    plt.savefig(p, dpi=80)
    print(p)
    # run_5 HV: when were the voltages actually 0
    hv = io.read_hv('run_5', 'background_0V')
    vcols = [c for c in hv.columns if c.endswith('vmon')]
    zero = hv[(hv[vcols].abs() < 2).all(axis=1)]
    out['run5_hv_all_zero_from'] = str(zero['timestamp'].iloc[0]) if len(zero) else None
    out['run5_hv_start'] = str(hv['timestamp'].iloc[0])
    json.dump(out, open(os.path.join(io.results_dir(), 'null_summary.json'), 'w'), indent=1)
    for k, v in out.items():
        if isinstance(v, dict):
            print(k)
            for kk, vv in v.items():
                print('   ', kk, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in vv.items()} if isinstance(vv, dict) else vv)
        else:
            print(k, v)


if __name__ == '__main__':
    main()
