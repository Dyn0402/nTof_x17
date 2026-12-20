"""Simulation figures: the validation against data and the scan of pillar size and spacing."""
import json, numpy as np, pandas as pd
from figs_data import *
from toy import CF, TH
def rows(tag): return J(f'toysum_{tag}.json')
def valid():
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw=dict(wspace=.22)); D = []
    for ax, c in zip(axs, 'AB'):
        v = np.array(J(f'valid_{c}.json')); r = np.array(J(f'cost_{c}.json')['res']); base = {}
        for k, n, mf in ((2, 'x view', COL[c]), (4, 'y view', 'white')):
            b = np.sqrt(np.average(r[:2, k] ** 2, weights=r[:2, 1])); ex = np.sign(r[:, k] - b) * np.sqrt(np.abs(r[:, k] ** 2 - b * b)); ax.errorbar(100 * r[:, 0], r[:, k] ** 2 - b * b, 2 * r[:, k] * r[:, k + 1], fmt=MK[c], color=COL[c], mec=COL[c], mew=1.4, mfc=mf, ms=5, label='data, ' + n); D += [(c, n, 100 * a, q, e) for a, q, e in zip(r[:, 0], r[:, k] ** 2 - b * b, 2 * r[:, k] * r[:, k + 1])]
        y = v[:, 2] ** 2 - v[0, 2] ** 2; ax.plot(100 * v[:, 0], y, color=fs.INK, lw=1.8, label='simulation'); ax.fill_between(100 * v[:, 0], y - 2 * v[:, 2] * v[:, 3], y + 2 * v[:, 2] * v[:, 3], color=fs.MUTED, alpha=.25, lw=0); D += [(c, 'simulation', 100 * a, q, 0) for a, q in zip(v[:, 0], y)]
        ax.axhline(0, color=fs.MUTED, lw=.8); ax.set(xlabel='share of the track in a pillar shadow (%)', ylim=(-.2, .8)); ax.set_title(f'Chamber {c}', loc='left', fontsize=10.5); ax.legend(fontsize=8.5, loc='upper left')
    axs[0].set_ylabel('added angle variance (deg²)'); save(fig, 'valid', pd.DataFrame(D, columns='chamber set x value err'.split()))
def scan():
    S = rows('bench'); Q = {'bench': J('charge_bench.json'), 'co2cf4': J('charge_co2cf4.json')}; fig, axs = plt.subplots(1, 2, figsize=(9.8, 4), gridspec_kw=dict(wspace=.24)); D = []
    fam = (('few, large: 4.5 mm spacing, Ø grows', [i for i, c in enumerate(CF) if c[1] == 4.5 and len(c) == 2 and c[0] > 0], 'o-', fs.INK), ('many, small: 2 to 3 mm spacing', [i for i, c in enumerate(CF) if c[1] < 4], 's', fs.DET_COLOR['A']), ('elongated, 2 mm long', [i for i, c in enumerate(CF) if len(c) == 3], 'D', fs.DET_COLOR['B']))
    for nm, ix, f, col in fam:
        x = np.array([100 * S[i]['cov'] for i in ix]); y = np.array([100 * Q['co2cf4']['0']['p80'][i] for i in ix]); r = np.array([np.mean([t['ratio'] for t in S[i]['th']]) for i in ix]); e = np.array([np.sqrt(np.sum([t['eratio'] ** 2 for t in S[i]['th']])) / 6 for i in ix])
        axs[0].plot(x, y, f, color=col, ms=6, lw=1.6, label=nm); axs[1].errorbar(x, r, e, fmt=f, color=col, ms=6, lw=1.6, label=nm); D += [(nm, 2 * CF[i][0], CF[i][1], a, b, 100 * Q['bench']['0']['p80'][i], c, d) for i, a, b, c, d in zip(ix, x, y, r, e)]
        for i, a, b, c in zip(ix, x, y, r):
            if nm[0] == 'f' or CF[i][1] < 4 and CF[i][0] >= .3 and x[list(ix).index(i)] > 4: axs[0].annotate(f'Ø{2*CF[i][0]:g}' + (f' / {CF[i][1]:g}' if CF[i][1] < 4 else ''), (a, b), xytext=(-5, 5) if nm[0] == 'f' else (6, {1.: -3, .8: 5, .6: 5}[2 * CF[i][0]]), textcoords='offset points', ha='right' if nm[0] == 'f' else 'left', fontsize=8, color=fs.INK)
    for ax in axs: ax.axvspan(4, 10, color=fs.COPPER, alpha=.13, lw=0); ax.set_xlabel('area shadowed by the pillars (%)'); ax.set_xlim(0, 19)
    axs[0].set(ylabel='tracks losing more than 80 % of their charge (%)', ylim=(-.5, 13)); axs[0].set_title('Head-on tracks, low-diffusion beam gas', loc='left', fontsize=10); axs[1].set(ylabel='angle spread / spread without pillars', ylim=(.95, 1.65)); axs[1].set_title('Mean of 0° to 30°, bench gas', loc='left', fontsize=10); axs[0].legend(fontsize=8.5, loc='upper left'); axs[1].text(7, 1.6, 'chambers A to E', ha='center', fontsize=8.5, color=fs.INK)
    save(fig, 'scan', pd.DataFrame(D, columns='family diameter spacing cover lost80_lowdiff lost80_bench angle_ratio err'.split()))
if __name__ == '__main__': valid(); scan()
