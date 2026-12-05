#!/usr/bin/env python3
"""gas_curves_earlier.py -- flash charge per 1e12 protons against resist HV, per gas, drift gap and frame (Feb, May),
with the e-folding voltage of the charge and the charge at the MIP-efficiency onset / plateau voltage noted in the
logbooks.  Fit: Q = exp(a_target + s (V - V0) [+ c (V-V0)^2/100]) on the sub-runs above V_MIN (where the flash charge
is measurable), a common slope for all targets of a set, reference target = the most populated one.
Also: absolute charge per 1e12 p at the onset compared with July (charge_configs results).
Output: results/gas_curves_earlier.csv, figures/gas_*.png, figures/gas_overview.png"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import earlier_lib as L
import compare_earlier as C

# (label, selection, V_onset [V], source of the onset, V_MIN for the fit)
SETS = [
    ('Feb He/Eth 30 mm Al', dict(camp='feb_beam', det='mx17_1', runs=list(range(19, 35))), None, 'no beam efficiency measured', 470),
    ('Feb He/Eth 6 mm Al (drift 1000 V)', dict(camp='feb_beam', det='mx17_1', runs=list(range(83, 112)), drift=1000), 530, 'logbook: plateau 525-535 V (6 mm)', 480),
    ('Feb He/Eth 6 mm carbon (drift 1000 V)', dict(camp='feb_beam', det='mx17_1', runs=list(range(125, 140)), drift=1000), 530, 'logbook: plateau 525-535 V (6 mm)', 480),
    ('Feb He/Eth 11 mm carbon (drift 800 V)', dict(camp='feb_beam', det='mx17_1', runs=list(range(140, 144)), drift=800), None, 'none', 480),
    ('Feb Ar/CF4/Iso 88/10/2 30 mm Al', dict(camp='feb_beam', det='mx17_1', runs=list(range(35, 42))), None, 'none', 470),
    ('Feb Ar/CF4/CO2 45/40/15 30 mm Al', dict(camp='feb_beam', det='mx17_1', runs=list(range(42, 48))), None, 'none', 760),
    ('Feb Ar/CF4 90/10 30 mm Al', dict(camp='feb_beam', det='mx17_1', runs=list(range(48, 60))), None, 'none (May: 630-635 V, other chambers)', 540),
    ('Feb Ar/CO2 70/30 30 mm Al', dict(camp='feb_beam', det='mx17_1', runs=list(range(62, 69))), 700, 'logbook: Cs onset 680 V, plateau 720 V', 660),
    ('Feb Ar/CO2 70/30 6 mm Al (drift 1000 V)', dict(camp='feb_beam', det='mx17_1', runs=list(range(69, 82)), drift=1000), 700, 'logbook: Cs onset 680 V, plateau 720 V', 660),
    ('Feb Ar/CO2 70/30 6 mm carbon (drift 1000 V)', dict(camp='feb_beam', det='mx17_1', runs=list(range(113, 125)), drift=1000), 700, 'logbook: Cs onset 680 V, plateau 720 V', 660),
    ('May Det-3 Ar/CF4 90/10 16 mm', dict(camp='may_beam', det='mx17_3', runs=list(range(11, 45))), 632, 'logbook: onset ~630-635 V', 560),
    ('May Det-4 Ar/CF4 90/10 30 mm', dict(camp='may_beam', det='mx17_4', runs=list(range(11, 45))), 632, 'logbook: onset ~630-635 V', 560),
    ('May Det-3 Ne/Iso 95/5 16 mm', dict(camp='may_beam', det='mx17_3', runs=list(range(45, 55))), 490, 'logbook: ~490 V', 440),
    ('May Det-4 Ne/Iso 95/5 30 mm', dict(camp='may_beam', det='mx17_4', runs=list(range(45, 55))), 490, 'logbook: ~490 V', 440),
    ('May Det-3 He/Eth 16 mm', dict(camp='may_beam', det='mx17_3', runs=list(range(55, 62))), 512, 'logbook: ~510-515 V', 470),
    ('May Det-4 He/Eth 30 mm', dict(camp='may_beam', det='mx17_4', runs=list(range(55, 62))), 512, 'logbook: ~510-515 V', 470),
    ('May Det-3 Ar/CF4/Iso 88/10/2 16 mm', dict(camp='may_beam', det='mx17_3', runs=list(range(64, 72))), 800, 'logbook: ~800 V', 700),
    ('May Det-4 Ar/CF4/Iso 88/10/2 30 mm', dict(camp='may_beam', det='mx17_4', runs=list(range(64, 72))), 800, 'logbook: ~800 V', 700),
]


def main():
    a = C.load()
    rows = []
    nset = len(SETS); ncol = 4; nrow = int(np.ceil(nset / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.3 * nrow)); axs = axs.ravel()
    for ax, (lab, sel, von, src, vmin) in zip(axs, SETS):
        s = C.pick(a, **sel, vlo=vmin)
        allv = C.pick(a, **sel)
        r = dict(set=lab, n_subruns=len(s), n_all=len(allv), v_min_fit=vmin, v_range=f'{allv.resist_v.min():.0f}-{allv.resist_v.max():.0f}' if len(allv) else '',
                 v_onset=von, onset_source=src, q_max_seen=float(allv.y.max()) if len(allv) else np.nan)
        ax.errorbar(allv.resist_v, allv.y, allv.ey, fmt='o', ms=2.5, color='grey', alpha=.5)
        if len(s) >= 4 and np.ptp(s.resist_v) >= 8:
            tg = s.target.fillna('?')
            ref = tg.value_counts().index[0]
            groups = [s[tg == ref]] + [s[tg == t] for t in tg.unique() if t != ref and (tg == t).sum() >= 2]
            labels = [ref] + [t for t in tg.unique() if t != ref and (tg == t).sum() >= 2]
            v0 = von if von else float(np.median(s.resist_v))
            f = C.fit(groups, v0, quad=False, slope=True)
            if f is not None:
                sig = np.sqrt(f['acov'][0, 0])
                r.update(ref_target=ref, slope_per_V=f['slope'], slope_err=f['dslope'], efold_V=1 / f['slope'] if f['slope'] > 0 else np.nan,
                         efold_err_V=f['dslope'] / f['slope'] ** 2 if f['slope'] > 0 else np.nan, v0=v0,
                         q_at_v0=float(np.exp(f['a'][0])), q_at_v0_lnerr=sig, chi2_dof=f['chi2'] / max(f['dof'], 1),
                         extrapolated=bool(von and (von > s.resist_v.max() + 5 or von < s.resist_v.min() - 5)))
                vv = np.linspace(vmin, allv.resist_v.max(), 50)
                ax.plot(vv, np.exp(f['a'][0] + f['slope'] * (vv - v0)), 'r-', lw=1.2)
                C.plot(groups, labels, f, '', '', ax=ax)
        if von: ax.axvline(von, color='green', ls='--', lw=.8)
        ax.set_title(lab + (f"\ne-fold {r.get('efold_V', np.nan):.0f} V; Q(onset) {r.get('q_at_v0', np.nan):.2f}" if 'efold_V' in r else '\n(no fit)'), fontsize=8)
        ax.set_yscale('symlog', linthresh=0.1)
        rows.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for ax in axs[nset:]: ax.axis('off')
    fig.tight_layout(); fig.savefig(os.path.join(L.OUTFIG, 'gas_overview.png'), dpi=110)
    pd.DataFrame(rows).to_csv(os.path.join(L.RES, 'gas_curves_earlier.csv'), index=False)


if __name__ == '__main__':
    main()
