#!/usr/bin/env python3
"""Figures for the shape fit: data vs model per plateau, residuals, D(t), amplitudes.

Reads <data>/cache/shape_fit_<variant>.pkl and results/shape_fit_<variant>.json.

usage: t02b_plots.py [--data DIR] [--variant NAME]
"""
import argparse
import json
import pickle

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import data_dir, fig_dir, RESULTS, MV_PER_COUNT_AUG, neutron_delay_ns
from shape_model import rebin, TGRID

D_EDGES_KEY = 'd_edges_rel_tref'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data')
    ap.add_argument('--variant', default='uniform')
    a = ap.parse_args()
    D = data_dir(a.data)
    FIG = fig_dir(D)
    with open(D / 'cache' / f'shape_fit_{a.variant}.pkl', 'rb') as f:
        c = pickle.load(f)
    S = json.load(open(RESULTS / f'shape_fit_{a.variant}.json'))
    data, pred, edges = c['data'], c['pred'], c['edges']
    cen = 0.5 * (edges[1:] + edges[:-1])

    # ---- data vs model, 12 representative waveforms --------------------------
    pick = [(700, r) for r in (570, 555, 540, 525, 510, 500)] + \
           [(600, r) for r in (570, 540)] + [(500, r) for r in (570, 550, 540, 530)]
    fig, axes = plt.subplots(4, 3, figsize=(14, 13), sharex=True)
    for ax, (dr, rs) in zip(axes.flat, pick):
        for d, p in zip(data, pred):
            if d['drift'] != dr or d['resist'] != rs or d['plateau'] == 24:
                continue
            col = 'C0' if d['cls'] == 'ded' else 'C1'
            pb = rebin(p, edges)
            m = cen < 3000
            ax.errorbar(cen[m] / 1e3, d['y'][m] * MV_PER_COUNT_AUG, d['e'][m] * MV_PER_COUNT_AUG,
                        fmt='.', ms=1.5, color=col, alpha=.5, lw=.5)
            ax.plot(cen[m] / 1e3, pb[m] * MV_PER_COUNT_AUG, color='k' if d['cls'] == 'ded' else 'grey',
                    lw=1)
        ax.set_title(f'drift {dr} V / resist {rs} V', fontsize=9)
        ax.grid(alpha=.3)
        ax.set_xlim(-1.8, 1.0)
    for ax in axes[-1]:
        ax.set_xlabel('time after PKUP peak (us)')
    for ax in axes[:, 0]:
        ax.set_ylabel('mean signal (mV)')
    fig.suptitle(f'Shape fit "{a.variant}": data (blue dedicated, orange parasitic) and model (black/grey); '
                 f'chi2/ndf = {S["chi2_ndf"]:.2f}', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f'shape_fit_{a.variant}_waveforms.png', dpi=110)
    plt.close(fig)

    # ---- pulls averaged over plateaus, against time ---------------------------
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for grp, col in (((570, 565, 560), 'C3'), ((550, 545, 540), 'C2'), ((530, 525, 520, 515, 510, 505, 500), 'C0')):
        rr, ff = [], []
        for d, p in zip(data, pred):
            if d['resist'] in grp:
                pb = rebin(p, edges)
                q = (d['y'] @ np.diff(edges)) / 1e3
                rr.append((d['y'] - pb) / max(q, 1e-9))
        rr = np.array(rr).mean(0)
        ax[0].plot(cen / 1e3, rr * 1e3, color=col, lw=.8, label=f'resist {min(grp)}-{max(grp)} V')
    ax[0].axhline(0, color='k', lw=.6)
    ax[0].set_ylabel('(data - model) / pulse charge\n(per us, x1e-3 ... per mil of charge per ns)')
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3)
    ax[0].set_title('Residuals, averaged over plateaus, normalised to each pulse\'s charge')
    for grp, col in (((570, 565, 560), 'C3'), ((550, 545, 540), 'C2'), ((530, 525, 520, 515, 510, 505, 500), 'C0')):
        pl = []
        for d, p in zip(data, pred):
            if d['resist'] in grp:
                pl.append((d['y'] - rebin(p, edges)) / d['e'])
        ax[1].plot(cen / 1e3, np.array(pl).mean(0), color=col, lw=.8)
    ax[1].axhline(0, color='k', lw=.6)
    ax[1].set_ylabel('mean pull')
    ax[1].set_xlabel('time after PKUP peak (us)')
    ax[1].set_xlim(-1.85, 3)
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / f'shape_fit_{a.variant}_residuals.png', dpi=110)
    plt.close(fig)

    # ---- D(t) ------------------------------------------------------------------
    de = np.array(S[D_EDGES_KEY])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    nsets = sum(1 for k in S if k.startswith('D_weights_'))
    for s in range(nsets):
        w = np.array(S[f'D_weights_{s}'])
        dens = w / np.diff(de)
        lab = ['all drifts'] if nsets == 1 else ['drift 700', 'drift 600', 'drift 500']
        ax[0].stairs(dens * 1e3, de, label=lab[s])
        ax[1].stairs(dens * 1e3, de, label=lab[s])
    if 'bootstrap' in S:
        W = np.array([b['D_weights_0'] for b in S['bootstrap']])
        dens_b = W / np.diff(de)[None, :]
        lo, hi = np.percentile(dens_b, [16, 84], axis=0)
        cc = 0.5 * (de[1:] + de[:-1])
        for a_ in ax:
            a_.errorbar(cc, (lo + hi) / 2 * 1e3, (hi - lo) / 2 * 1e3, fmt='none', color='k', lw=.8,
                        label='bootstrap 68 %')
    for E, lab in ((100, '100 MeV'), (20, '20'), (10, '10'), (1, '1 MeV')):
        dt = neutron_delay_ns(E)
        for a_ in ax:
            a_.axvline(dt, color='grey', ls=':', lw=.8)
        ax[1].text(dt, ax[1].get_ylim()[1] if False else 0, f' {lab}', fontsize=7, rotation=90,
                   va='bottom', color='grey')
    ax[0].set_xlim(-60, 1000)
    ax[0].set_xlabel('time after the scintillator flash onset T_REF (ns)')
    ax[0].set_ylabel('D(t), fraction per us')
    ax[0].set_title('Recovered deposition-time profile (linear)')
    ax[0].legend(fontsize=8)
    ax[1].set_xscale('symlog', linthresh=100)
    ax[1].set_yscale('log')
    ax[1].set_xlim(-60, 18000)
    ax[1].set_xlabel('time after T_REF (ns)')
    ax[1].set_title('Same, log scales; dotted: neutron delays at 19.5 m')
    for a_ in ax:
        a_.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / f'shape_fit_{a.variant}_D.png', dpi=120)
    plt.close(fig)

    # ---- amplitudes vs resist ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    Ap = S['A_pC']
    P = {d['plateau']: (d['drift'], d['resist']) for d in data}
    fits = {}
    for dr, col in ((700, 'C0'), (600, 'C1'), (500, 'C2')):
        pts = sorted((P[int(p)][1], v) for p, v in Ap.items() if P[int(p)][0] == dr and int(p) != 24)
        v = np.array([q[0] for q in pts], float)
        q = np.array([q[1] for q in pts])
        sl, ic = np.polyfit(v, np.log(q), 1)
        fits[dr] = dict(e_fold_V=float(1 / sl), A_at_540_pC=float(np.exp(ic + sl * 540)))
        ax.semilogy(v, q, 'o', color=col, label=f'drift {dr} V: e-fold {1 / sl:.1f} V')
        ax.semilogy(v, np.exp(ic + sl * v), '-', color=col, lw=.8)
    ax.set_xlabel('resist voltage (V)')
    ax.set_ylabel('sag-free amplitude A (pC, per mean PKUP)')
    ax.grid(alpha=.3, which='both')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f'shape_fit_{a.variant}_amplitudes.png', dpi=120)
    plt.close(fig)
    print(json.dumps(fits, indent=1))
    S['amplitude_fits'] = {str(k): v for k, v in fits.items()}
    with open(RESULTS / f'shape_fit_{a.variant}.json', 'w') as f:
        json.dump(S, f, indent=1)


if __name__ == '__main__':
    main()
