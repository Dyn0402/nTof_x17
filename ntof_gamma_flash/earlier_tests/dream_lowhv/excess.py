"""excess.py -- when does the charge that a target adds arrive?

For two configurations of the same period (same gap, frame, distance), the flash current with a target
and without it (or with lead, which adds little charge), each scaled to its charge per 1e12 protons at
the common voltage V0 (charge.py fit), are subtracted. The difference is the current added by the target.
Its time profile is compared with the no-target current: prompt photons from the target would add
charge at the onset; slower particles (neutrons scattered by the target) add it later.

Uses the unfolded currents of timeprof.py (results/timeprof_waves.npz) and the fits of charge.py.

    ../../../.venv/bin/python excess.py
Outputs: results/excess.csv, out/excess_current.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lh_io as io  # noqa: E402
import tp_lib as tl  # noqa: E402

PAIRS = [  # (label, with target, reference)
    ('carbon - empty, 6 mm carbon frame', 'cf6_carbon_20', 'cf6_empty_20'),
    ('B4C - empty, 6 mm carbon frame', 'cf6_b4c_20', 'cf6_empty_20'),
    ('carbon - lead, 6 mm Al frame', 'al6_carbon_20', 'al6_lead_20'),
    ('B4C - lead, 6 mm Al frame', 'al6_b4c_20', 'al6_lead_20'),
    ('carbon - none, 30 mm Al frame', 'al30_carbon_20', 'al30_none_20'),
]


def main():
    W = np.load(os.path.join(io.results_dir(), 'timeprof_waves.npz'))
    F = pd.read_csv(os.path.join(io.results_dir(), 'charge_fits.csv'))
    F = F[F.cls == 'ded'].set_index(['key', 'feu'])
    rows = []
    fig, axs = plt.subplots(len(PAIRS), 1, figsize=(9, 2.8 * len(PAIRS)))
    for ax, (lab, a, b) in zip(axs, PAIRS):
        for feu in (4,):
            ta, tb = W[f'{a}|{feu}|tgr'], W[f'{b}|{feu}|tgr']
            Ia = W[f'{a}|{feu}|I'] / W[f'{a}|{feu}|I'].sum() * F.loc[(a, feu), 'Q0_per_1e12']
            Ib = W[f'{b}|{feu}|I'] / W[f'{b}|{feu}|I'].sum() * F.loc[(b, feu), 'Q0_per_1e12']
            t = ta
            Ib = np.interp(t, tb, Ib)
            X = Ia - Ib
            end = 3500.0 if '30 mm' in lab else 1400.0
            t_lo = t[0] + 100.0
            sa = tl.current_stats(t, Ia, t_lo, end)
            sb = tl.current_stats(t, Ib, t_lo, end)
            sx = tl.current_stats(t, np.clip(X, 0, None), t_lo, end)
            m = t < 8000
            late = lambda I: float(I[(t >= end) & m].sum() / I[m].sum())  # noqa: E731
            rows.append(dict(pair=lab, feu=feu, Q_target=F.loc[(a, feu), 'Q0_per_1e12'], Q_ref=F.loc[(b, feu), 'Q0_per_1e12'],
                             ref_t10=sb['t10'], ref_t50=sb['t50'], ref_t90=sb['t90'],
                             excess_t10=sx['t10'], excess_t50=sx['t50'], excess_t90=sx['t90'],
                             late_frac_ref=late(Ib), late_frac_excess=late(np.clip(X, 0, None)), t_end=end))
            ax.step(t / 1000, Ia, where='post', lw=1, label=f'{a}')
            ax.step(t / 1000, Ib, where='post', lw=1, label=f'{b}')
            ax.step(t / 1000, X, where='post', lw=1.5, color='k', label='difference = added by the target')
        ax.axhline(0, color='k', lw=.5)
        ax.set_xlim(0, 4)
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
        ax.set_title(f'{lab} (FEU 4, current per 20 ns, fC per channel per 1e12 p at V0)', fontsize=9)
    axs[-1].set_xlabel('t in DREAM window [us]')
    plt.tight_layout()
    plt.savefig(os.path.join(io.out_root(), 'excess_current.png'), dpi=80)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(io.results_dir(), 'excess.csv'), index=False, float_format='%.4g')
    pd.set_option('display.width', 250)
    print(df.round(3).to_string())


if __name__ == '__main__':
    main()
