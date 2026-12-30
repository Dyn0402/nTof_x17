"""maps.py -- muon efficiency of the liquid of B in 7.5 cm squares next to A, C and D; PMT direction; closure on the C4 table.

Outputs in $WORK_DATA/ntof_arm_b/: ntof_muon_eff_B.csv (arm,i,j,n,fired; i along u, j along v, 75 mm squares from -225 mm, the format of
lnl_x17/thick_plastics/out/ntof_muon_eff.csv), ntof_muon_eff_like_for_like.csv (same, all arms with the angle error of B),
ntof_muon_eff_own.csv (A, C, D with their own angle), summary.csv, pmt_side.csv, figures/*.png

    python -m ntof_scint_stack.arm_b.maps
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ntof_scint_stack.arm_b.common import ARMS, GEO, OUT, WORK, cross, fired, tagged
from ntof_scint_stack.extract import hit_columns

SHARED = '/media/dylan/data/x17/scint_stack'
FIG = OUT / 'figures'


def wilson(k, n):
    p, z = k / n, 1.0
    d = 1 + z ** 2 / n
    c, h = (p + z ** 2 / 2 / n) / d, z * np.sqrt(p * (1 - p) / n + z ** 2 / 4 / n ** 2) / d
    return c - h, c + h


def grid(x):
    x = x.assign(i=np.floor((x.u_l + 225) / 75).clip(0, 5).astype(int), j=np.floor((x.v_l + 225) / 75).clip(0, 5).astype(int))
    return x.groupby(['arm', 'i', 'j']).lf_on.agg(n='size', fired='sum').reset_index()


def c4_closure():
    """This code on the C4 track table (its geometry, alignment and MIP references) must return the published 298/535, 81/581, 111/308."""
    C = WORK / 'ntof_liquid_study' / 'c4'
    d = pd.read_parquet(C / 'mip_cosmic.parquet').reset_index(drop=True)
    cal = json.load(open(f'{SHARED}/ana/meta.json'))['cal']
    G, R = pd.read_csv(f'{SHARED}/geometry.csv'), pd.read_csv(C / 'c1' / 'mip_per_bar.csv')
    out = []
    for a in 'ACD':
        t = d[(d.arm == a) & (d.n_trk == 1)].reset_index(drop=True)
        g = G[G.arm == a].iloc[0].to_dict()
        g['plas_gap'], g['plas_lo'], g['plas_hi'] = .5 * (g['plas_u_1'] + g['plas_u_2']), g['plas_u_1'] - 100, g['plas_u_2'] + 100
        P = fired(cross(t.u_mm, t.v_mm, t.tu, t.tv, a, (cal[a]['off_w'], cal[a]['off_p']), g), t[hit_columns('on') + hit_columns('off')])
        m = tagged(P, R[(R.arm == a) & (R['sample'] == 'both')].set_index('bar').mpv.to_dict())
        out.append(P[m].assign(arm=a))
    return pd.concat(out, ignore_index=True)


def slope(x, y):
    """Least-squares slope and error."""
    X = x - x.mean()
    b = (X * (y - y.mean())).sum() / (X ** 2).sum()
    r = y - y.mean() - b * X
    return b, np.sqrt((r ** 2).sum() / (len(x) - 2) / (X ** 2).sum())


def main():
    FIG.mkdir(exist_ok=True)
    S = {s: pd.read_parquet(OUT / f'muons_{s}.parquet') for s in ('own', 'opp', 'wide')}
    S = {s: x[x.tag] for s, x in S.items()}
    C4 = c4_closure()
    best = pd.concat([S['opp'][S['opp'].arm == 'B'], S['wide'][(S['wide'].arm == 'B') & ~S['wide'].eid.isin(S['opp'][S['opp'].arm == 'B'].eid)]], ignore_index=True)
    grid(best).to_csv(OUT / 'ntof_muon_eff_B.csv', index=False)
    grid(S['wide']).to_csv(OUT / 'ntof_muon_eff_like_for_like.csv', index=False)
    grid(S['own']).to_csv(OUT / 'ntof_muon_eff_own.csv', index=False)
    rows, pm = [], []
    for s, X in (('C4 table, this code', C4), ('own', S['own']), ('wide', S['wide']), ('opp', S['opp']), ('B map (opp + wide)', best)):
        for a in ARMS:
            x = X[X.arm == a]
            if not len(x):
                continue
            n, k = len(x), int(x.lf_on.sum())
            lo, hi = wilson(k, n)
            rows.append(dict(sample=s, arm=a, n=n, fired=k, off=int(x.lf_off.sum()), eff=k / n, lo=lo, hi=hi, amp_med_mv=x.la[x.lf_on].median(), cos_med=x.cos.median()))
            for ax in 'uv':
                y = x[x.lf_on & (x.la > 0)]
                b, e = slope(x[f'{ax}_l'].to_numpy(), x.lf_on.to_numpy(float))
                c, f = slope(y[f'{ax}_l'].to_numpy(), np.log(y.la.to_numpy(float)))
                pm.append(dict(sample=s, arm=a, axis=ax, eff_per_100mm=b * 100, err=e * 100, lnamp_per_100mm=c * 100, lnamp_err=f * 100))
    R, Q = pd.DataFrame(rows), pd.DataFrame(pm)
    R.to_csv(OUT / 'summary.csv', index=False)
    Q.to_csv(OUT / 'pmt_side.csv', index=False)
    with pd.option_context('display.width', 200):
        print(R.round(3).to_string(index=False), '\n', Q.round(3).to_string(index=False))

    e = np.arange(-225, 226, 75)
    fig, ax = plt.subplots(2, 4, figsize=(15, 8), constrained_layout=True)
    for r, (lab, X) in enumerate((('own chamber angle', S['own']), ("chamber B's angle error in all arms", S['wide']))):
        for c, a in enumerate(ARMS):
            x, lab_a = X[X.arm == a], lab
            if r == 0 and a == 'B':
                x, lab_a = S['opp'][S['opp'].arm == 'B'], 'lines measured by chamber D'
            q = ax[r, c]
            Z = np.full((6, 6), np.nan)
            for g in grid(x).itertuples():
                if g.n >= 3:
                    Z[g.j, g.i] = g.fired / g.n
                    q.text(e[g.i] + 37, e[g.j] + 37, f'{100 * g.fired / g.n:.0f}\n({g.n})', ha='center', va='center', fontsize=8, color='white' if g.fired / g.n < .55 else 'black')
            im = q.imshow(Z, origin='lower', extent=(-225, 225, -225, 225), vmin=0, vmax=1, cmap='viridis')
            q.set_title(f'{a}: {100 * x.lf_on.mean():.0f} % of {len(x)}\n{lab_a}', fontsize=10, pad=16)
            q.annotate('PMT', dict(A=(228, 0), D=(228, 0), B=(0, 228), C=(0, 228))[a], fontsize=8, color='crimson', ha='left' if a in 'AD' else 'center', va='center' if a in 'AD' else 'bottom', annotation_clip=False)
            q.set_xlabel('u on the cell (mm)')
            q.set_ylabel('v on the cell, up (mm)')
    fig.colorbar(im, ax=ax, label='muon efficiency of the liquid', shrink=.7)
    fig.savefig(FIG / 'liquid_maps.png', dpi=130)

    fig, ax = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True, sharey='row')
    for c, a in enumerate(ARMS):
        for r, k in enumerate('uv'):
            for s, X, col, o in (('own angle', S['own'], 'k', -4), ("B's angle error", S['wide'], 'tab:orange', 0), ('opposite chamber', S['opp'], 'tab:blue', 4)):
                x = X[X.arm == a]
                p = [(lo + 37.5 + o, g.lf_on.sum(), len(g)) for lo in e[:-1] for g in [x[(x[f'{k}_l'] >= lo) & (x[f'{k}_l'] < lo + 75)]] if len(g) >= 4]
                if p:
                    m, f, n = map(np.array, zip(*p))
                    lo, hi = wilson(f, n)
                    ax[r, c].errorbar(m, f / n, yerr=(np.maximum(f / n - lo, 0), np.maximum(hi - f / n, 0)), fmt='o', color=col, ms=4, label=s)
            ax[r, c].set_ylim(0, 1.05)
            ax[r, c].set_xlabel(f'{k} on the cell (mm)')
            ax[r, c].set_title(a)
    ax[0, 0].set_ylabel('muon efficiency')
    ax[1, 0].set_ylabel('muon efficiency')
    ax[0, 0].legend(fontsize=8)
    fig.savefig(FIG / 'liquid_profiles.png', dpi=130)

    # in-beam maps of the three layers, made by ntof_scint_stack.ana
    fig, ax = plt.subplots(3, 4, figsize=(15, 11), constrained_layout=True)
    for r, (lay, hi, lab) in enumerate((('wall_full', 1, 'wall group lit'), ('plas_full', 1, 'plastic bar lit'), ('liq_full', .15, 'liquid lit (mostly electrons)'))):
        for c, a in enumerate(ARMS):
            d = OUT / 'scint' / 'ana' if a == 'B' else GEO.parent / 'ana'
            m = pd.read_parquet(d / f'eff_map_{a}.parquet')
            m = m[(m.layer == lay) & (m['sample'] == 'all_late') & (m.n >= 30)]
            im = ax[r, c].scatter(m.x, m.y, c=m.eff, marker='s', s=70, cmap='viridis', vmin=.8 if hi == 1 else 0, vmax=hi)
            ax[r, c].set_title(f'{a}: {lab}', fontsize=10)
            ax[r, c].set_xlim(-250, 250)
            ax[r, c].set_ylim(-250, 250)
            ax[r, c].set_aspect('equal')
            ax[r, c].set_xlabel('u (mm)')
        ax[r, 0].set_ylabel('v, up (mm)')
        fig.colorbar(im, ax=ax[r], shrink=.8, label='net fraction')
    fig.savefig(FIG / 'beam_maps.png', dpi=110)


if __name__ == '__main__':
    main()
