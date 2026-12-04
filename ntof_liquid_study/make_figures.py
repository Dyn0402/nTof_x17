#!/usr/bin/env python3
"""
make_figures.py -- the figures of the liquid study, from its outputs under $WORK_DATA/ntof_liquid_study/.

    python -m ntof_liquid_study.make_figures [--configs nom,R70,spec10,...]

fig1_spe.png       the single photoelectron of each cell, and the area of a pulse against its amplitude
fig2_maps.png      the muon efficiency over the face of cells A, C, D (data)
fig3_profiles.png  efficiency and fired amplitude along the PMT axis, data against models
fig4_fits.png      the fitted light scale and the likelihood of each model
fig5_pulse.png     the mean muon-sized pulse, data against models
fig6_designs.png   light collection along the bar for the design candidates
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study'
FIG = WORK / 'figures'
# the C4 table rebuilt on y-up tracks (data/c4_rebuild.py); the shared 2026-10-08 table has v mirrored
C4 = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study' / 'c4' / 'c4' / 'liquid_tagged.parquet'
COL = {'A': '#2b6cb0', 'B': '#7b3294', 'C': '#c05621', 'D': '#2f855a'}


def fig_spe():
    z = np.load(WORK / 'spe' / 'all_t13' / 'spe_tail.npz')
    cal = json.loads((WORK / 'spe' / 'spe_calib.json').read_text())
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for d in 'ABCD':
        t = z[f'LIQ{d}_tail']
        t = t[t[:, 3] < 400]
        ax[0].hist(t[:, 2], bins=np.arange(-5, 70, 1.5), histtype='step', density=True, color=COL[d],
                   label=f'{d}: mean {cal[d]["thr1p3"]["spe_area_mean"]:.1f} mV·ns')
        s = z[f'LIQ{d}_mean_spe']
        ax[1].plot(np.arange(-20, 40), s, color=COL[d], label=d)
        c = cal[d]['area_vs_amp']
        ax[2].plot([x['amp_med'] for x in c], [x['area_med'] / cal[d]['thr1p3']['spe_area_mean'] for x in c], 'o-',
                   color=COL[d], label=d)
    ax[0].set_xlabel('pulse area (mV·ns)')
    ax[0].set_title('isolated small pulses in the pulse tails')
    ax[0].legend()
    ax[1].set_xlabel('time from the peak (ns)')
    ax[1].set_ylabel('mV')
    ax[1].set_title('mean single photoelectron (dark pulses)')
    ax[1].legend()
    ax[2].set_xscale('log')
    ax[2].set_yscale('log')
    ax[2].set_xlabel('pulse amplitude (mV)')
    ax[2].set_ylabel('photoelectrons (area / SPE area)')
    ax[2].set_title('photoelectrons against amplitude')
    for d, thr in (('A', 16), ('C', 18), ('D', 17)):
        ax[2].axvline(thr, color=COL[d], ls=':', lw=1)
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(FIG / 'fig1_spe.png', dpi=110)


def fig_maps():
    d = pd.read_parquet(C4)
    d = d[d['sample'] == 'cosmic']
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    B = np.arange(-225, 226, 50)
    for j, a in enumerate('ACD'):
        x = d[d.arm == a]
        n, _, _ = np.histogram2d(x.u_l, x.v_l, bins=[B, B])
        k, _, _ = np.histogram2d(x.u_l, x.v_l, bins=[B, B], weights=x.lf_on.astype(float))
        e = np.where(n >= 5, k / np.maximum(n, 1), np.nan)
        im = ax[j].imshow(e.T, origin='lower', extent=[-225, 225, -225, 225], vmin=0, vmax=1, cmap='viridis')
        for (i, jj), v in np.ndenumerate(n):
            if v >= 5:
                ax[j].text(B[i] + 25, B[jj] + 25, f'{e[i, jj]:.2f}', ha='center', va='center', fontsize=7, color='w')
        pmt = 'PMT at right (+u)' if a in 'AD' else 'PMT at top (+v)'
        ax[j].set_title(f'cell {a}: muon efficiency ({pmt})')
        ax[j].set_xlabel('u (mm)')
        ax[j].set_ylabel('v (mm, up)')
        plt.colorbar(im, ax=ax[j], fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG / 'fig2_maps.png', dpi=110)


def fig_profiles(cmp_dir: Path, configs: list[str]):
    best = pd.read_csv(cmp_dir / 'summary.csv').set_index(['arm', 'config']).sigma
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    for j, a in enumerate('ACD'):
        first = True
        for c in configs:
            if a in 'AD' and c.startswith('C_') or (a, c) not in best.index:
                continue
            f = cmp_dir / f'profile_{a}_{c}_s{best[(a, c)]:g}.csv'
            if not f.exists():
                continue
            p = pd.read_csv(f)
            if first:
                err = np.sqrt(p.eff_data * (1 - p.eff_data) / p.n)
                ax[0, j].errorbar(p.y, p.eff_data, err, fmt='ko', label='data', zorder=5)
                ax[1, j].plot(p.y, p.amp_data, 'ko', label='data', zorder=5)
                first = False
            ax[0, j].plot(p.y, p.eff_model, '-', label=f'{c} (σ {best[(a, c)]:g} cm)')
            ax[1, j].plot(p.y, p.amp_model, '-', label=c)
        ax[0, j].set_title(f'cell {a}: muon efficiency along the PMT axis')
        ax[0, j].set_ylim(0, 1)
        ax[1, j].set_title(f'cell {a}: median amplitude of fired muons')
        ax[1, j].set_ylabel('mV')
        for r in (0, 1):
            ax[r, j].set_xlabel('cell y (cm), PMT at +y')
            ax[r, j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / 'fig3_profiles.png', dpi=110)


def fig_fits(cmp_dir: Path):
    T = pd.read_csv(cmp_dir / 'summary.csv')
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
    order = T.groupby('config').d_m2lnL.mean().sort_values().index
    pos = {c: i for i, c in enumerate(order)}
    for a in 'ACD':
        x = T[T.arm == a]
        ax[0].plot(x.config.map(pos), x.d_m2lnL, 'o', color=COL[a], label=a)
        ax[1].plot(x.config.map(pos), x.s_best, 'o', color=COL[a], label=a)
    for a_ in ax:
        a_.set_xticks(range(len(order)), order)
    ax[1].axhline(1.0, color='k', ls=':', lw=1)
    ax[1].text(0, 1.05, 'nominal liquid and PMT (s = 1)', fontsize=8)
    ax[0].set_ylabel('Δ(−2 ln L) to the best model of the cell')
    ax[0].set_yscale('symlog', linthresh=10)
    ax[1].set_ylabel('fitted light scale s')
    ax[1].set_yscale('log')
    for a_ in ax:
        a_.tick_params(axis='x', rotation=60)
        a_.legend()
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / 'fig4_fits.png', dpi=110)


def fig_pulse():
    f = WORK / 'pulse' / 'pulse_A.npz'
    if not f.exists():
        return
    z = np.load(f)
    t = z['t']
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
    for a_ in ax:
        a_.plot(t, z['data'], 'k-', lw=2, label='data, cell A')
        for k in z.files:
            if k not in ('nom', 'nom_t3', 'spec50_t3', 'spec30_t3', 'black_t3', 'scint only, fast 4.4 ns'):
                continue
            a_.plot(t, z[k], label=k)
        a_.set_xlabel('time from the peak (ns)')
        a_.legend(fontsize=7)
    ax[0].set_xlim(-10, 40)
    ax[1].set_xlim(-10, 160)
    ax[1].set_yscale('log')
    ax[1].set_ylim(1e-3, 1.2)
    ax[0].set_title('mean pulse of 20-60 mV, normalised to the peak')
    ax[1].set_title('the same, log scale')
    fig.tight_layout()
    fig.savefig(FIG / 'fig5_pulse.png', dpi=110)


def fig_designs():
    f = WORK / 'design' / 'design_profiles.csv'
    if not f.exists():
        return
    P = pd.read_csv(f)
    T = pd.read_csv(WORK / 'design' / 'designs.csv').set_index('design')
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for d, p in P.groupby('design'):
        ax[0].plot(p.x, 1e4 * p.p_sum, '-o', ms=3, label=d)
    ax[0].set_xlabel('position along the bar (cm)')
    ax[0].set_ylabel('pe/MeV, sum of the ends (nominal scale)')
    ax[0].set_yscale('log')
    ax[0].legend(fontsize=6)
    T = T.sort_values('pe_per_mev_nominal')
    ax[1].barh(T.index, T.pe_per_mev_nominal)
    ax[1].set_xscale('log')
    ax[1].set_xlabel('pe/MeV (nominal scale)')
    fig.tight_layout()
    fig.savefig(FIG / 'fig6_designs.png', dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cmp', default=str(WORK / 'compare' / 'all'))
    ap.add_argument('--configs', default='nom,nom_t3,R60_t3,spec50_t3,spec30_t3,black_t3,C_spec50_t3,C_spec50_t3_air500')
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_spe()
    fig_maps()
    cmp_dir = Path(args.cmp)
    if (cmp_dir / 'summary.csv').exists():
        fig_profiles(cmp_dir, args.configs.split(','))
        fig_fits(cmp_dir)
    fig_pulse()
    fig_designs()
    print('figures in', FIG)


if __name__ == '__main__':
    main()
