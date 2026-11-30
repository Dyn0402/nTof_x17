#!/usr/bin/env python3
"""figs.py -- the figures of the sharing study, from results/results.json, results/mountings.json and the arrays that
analyze.py and mountings.py leave in $SHARING_WORK.  -> figures/*.png"""
import json
import os
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import lib as L

sys.path.insert(0, os.path.join(L.REPO, 'sept26_prelim_analysis'))
import figstyle as fs  # noqa: E402

fs.use()
matplotlib.rcParams['lines.markeredgewidth'] = 1.1
os.makedirs(L.FIG, exist_ok=True)
R = json.load(open(f'{L.RES}/results.json'))
ARR = pickle.load(open(f'{L.WORK}/arrays.pkl', 'rb'))
CX, CY, CG = '#0072B2', '#D55E00', fs.MUTED
EXT = (-170, 170, -150, 150)


def save(fig, name):
    fig.savefig(f'{L.FIG}/{name}.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def cellmap(ax, M, title, unit, cmap='RdBu_r', sym=True, fmt='%.0f', scale=1.0):
    A = scale * (M - (np.nanmean(M) if sym else 0.0))
    v = np.nanmax(np.abs(A)) if sym else None
    im = ax.imshow(A.T, origin='lower', extent=EXT, cmap=cmap, vmin=-v if sym else np.nanmin(A), vmax=v if sym else np.nanmax(A), aspect='equal')
    n = M.shape[0]
    eu, ew = L.cell_edges(n)
    for a in range(n):
        for b in range(n):
            if np.isfinite(A[a, b]):
                rgba = im.cmap(im.norm(A[a, b]))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                ax.text(50 * (eu[a] + eu[a + 1]), 50 * (ew[b] + ew[b + 1]), fmt % A[a, b], ha='center', va='center', fontsize=7.5,
                        color=fs.INK if lum > 0.5 else 'white')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('x from the center (mm)')
    ax.grid(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7.5)


# ---- fig 1: the three maps of chamber A
c1, c2 = ARR['cells_run1'], ARR['cells_run2']
fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.7), sharey=True)
cellmap(ax[0], c2['xf1'], 'f1 of the X strips', '', cmap='viridis', sym=False, fmt='%.2f')
cellmap(ax[1], c2['yf3'], 'f3 of the Y strips', '', cmap='viridis', sym=False, fmt='%.2f')
dv = np.nanmean(np.stack([c1['dv'] - np.nanmean(c1['dv']), c2['dv'] - np.nanmean(c2['dv'])]), axis=0)
cellmap(ax[2], dv, 'ln(v_x / v_y), mean removed (%)', '', fmt='%+.1f', scale=100)
ax[0].set_ylabel('y from the center (mm)')
fig.tight_layout()
save(fig, 'maps_A')

# ---- fig 2: residual against the sharing, cell by cell, with the slope of the re-fit
SX = R['sensitivity']['S_x_per_f1'][0]
SY = R['sensitivity']['S_y_per_f3'][0]
fig, ax = plt.subplots(1, 2, figsize=fs.WIDE)
for a, (key, fk, S, col, lab) in zip(ax, (('r_x', 'xf1', SX, CX, 'X strips'), ('r_y', 'yf3', SY, CY, 'Y strips'))):
    allx, ally = [], []
    for c, mk, rl in ((c1, 'o', 'Run 1'), (c2, 's', 'Run 2')):
        x, y = c[fk].ravel(), 100 * (c[key] - np.nanmean(c[key])).ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        a.plot(x[ok], y[ok], mk, color=col, ms=5.5, mfc='white' if mk == 's' else col, mec=col, label=rl)
        allx += list(x[ok]); ally += list(y[ok])
    xx = np.array([min(allx), max(allx)])
    a.plot(xx, 100 * S * (xx - np.mean(allx)), '-', color=fs.INK, lw=1.4, label='slope measured with the re-fit\n(not fitted to these points)')
    a.set_xlabel(('f1 of the X strips' if fk == 'xf1' else 'f3 of the Y strips') + ' in the cell')
    a.set_title(lab, fontsize=10.5)
    a.legend(frameon=False, fontsize=8.5)
ax[0].set_ylabel('velocity in the cell relative to the\nvalue expected from the gap (%)')
save(fig, 'cells_vs_sharing')

# ---- fig 3: the re-fit
rv = R['refit']['variants']
fig, ax = plt.subplots(1, 2, figsize=fs.WIDE)
for k, col, lab in (('sx_lo', CX, 'X footprint -15 %'), ('sx_hi', CX, 'X footprint +15 %')):
    d = rv[k]['model_shape_change'][0]
    ax[0].errorbar(d, 100 * rv[k]['x']['dlnv'][0], 100 * rv[k]['x']['dlnv'][1], fmt='o', color=col, ms=6)
    ax[0].annotate(lab, (d, 100 * rv[k]['x']['dlnv'][0]), textcoords='offset points', xytext=(8, 4) if d < 0 else (-8, 8), ha='left' if d < 0 else 'right', fontsize=8.5, color=col)
for k, col, lab in (('dy_lo', CY, 'Y spreading x 0.7'), ('dy_hi', CY, 'Y spreading x 1.3')):
    d = rv[k]['model_shape_change'][2]
    ax[0].errorbar(d, 100 * rv[k]['y']['dlnv'][0], 100 * rv[k]['y']['dlnv'][1], fmt='s', color=col, ms=6)
    ax[0].annotate(lab, (d, 100 * rv[k]['y']['dlnv'][0]), textcoords='offset points', xytext=(8, -3) if d < 0 else (-8, -12), ha='left' if d < 0 else 'right', fontsize=8.5, color=col)
ax[0].axhline(0, color=fs.LINE, lw=0.8); ax[0].axvline(0, color=fs.LINE, lw=0.8)
ax[0].set_xlabel('change of the sharing of the model\n(f1 for the X strips, f3 for the Y strips)')
ax[0].set_ylabel('change of the fitted velocity (%)')
ax[0].set_title('Response of the fitted velocity', fontsize=10.5)
eb = np.linspace(-1.7, 1.7, 7)
for k, col, lab in (('sx_hi', '#b04a3a', 'X footprint +15 % (wider)'), ('sx_lo', '#2a7f62', 'X footprint -15 % (narrower)')):
    U, rel = ARR[f'refit_{k}']['U'], ARR[f'refit_{k}']['rel']
    xs, ys, es = [], [], []
    for a_, b_ in zip(eb[:-1], eb[1:]):
        m = (U >= a_) & (U < b_)
        if m.sum() > 30:
            xs.append(100 * U[m].mean()); ys.append(100 * np.mean(rel[m])); es.append(100 * np.std(rel[m]) / np.sqrt(m.sum()))
    ax[1].errorbar(xs, ys, es, fmt='o-', color=col, ms=4.5, lw=1.1, label=lab)
ax[1].axhline(0, color=fs.LINE, lw=0.8)
ax[1].set_xlabel('x from the center (mm)')
ax[1].set_ylabel('change of the $\\chi^2$ of the X fit (%)')
ax[1].set_title('Preferred footprint across the chamber', fontsize=10.5)
fig.tight_layout()
ax[1].legend(frameon=False, fontsize=8.5)
save(fig, 'refit')

# ---- fig 4: d ln v / d ln T before and after
fig, ax = plt.subplots(figsize=fs.FIG)
xs = {4: -0.22, 6: 0.0, 8: 0.22}
for i, (vv, lab) in enumerate((('vx', 'X strips'), ('vy', 'Y strips'), ('vm', 'mean of the\ntwo views'))):
    for nn in (4, 6, 8):
        s = R['slopes'][f'{nn}|{vv}|smooth']
        ax.errorbar(i + xs[nn] - 0.035, s['measured'][0], s['measured'][1], fmt='o', color=fs.MUTED, ms=5.5, mfc='white', mec=fs.MUTED, label='as measured' if (i, nn) == (0, 4) else None)
        ax.errorbar(i + xs[nn] + 0.035, s['corrected'][0], s['corrected'][1], fmt='o', color=fs.ACCENT, ms=5, label='sharing term removed' if (i, nn) == (0, 4) else None)
        if i == 0:
            ax.text(i + xs[nn], -0.92, f'{nn}x{nn}\ncells', ha='center', fontsize=7.5, color=fs.MUTED)
ax.axhline(L.BETA_SLOPE, color=CG, lw=1.0, ls='--'); ax.text(2.45, L.BETA_SLOPE + 0.012, 'change of the gap (Magboltz)', ha='right', fontsize=8.5, color=CG)
ax.axhline(-1, color=CG, lw=1.0, ls=':'); ax.text(2.45, -0.985, 'change of the gas', ha='right', fontsize=8.5, color=CG)
ax.set_xticks(range(3)); ax.set_xticklabels(['X strips', 'Y strips', 'mean of the\ntwo views'])
ax.set_ylim(-1.05, -0.25); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel('d ln v / d ln T, smooth part')
ax.legend(frameon=False, fontsize=8.5, loc='lower right', bbox_to_anchor=(1.0, 0.12))
save(fig, 'slopes')

# ---- fig 5: one registration phase (chambers A and E)
fig, axs = plt.subplots(2, 2, figsize=(9.6, 6.6))
eb = np.linspace(-1.7, 1.7, 9)
for row, (key, chn) in enumerate((('phase', 'A'), ('phase_E', 'E'))):
    ph = ARR[key]
    p, U, W, f, a = ph['p'], ph['U'], ph['W'], ph['f'], ph['a']
    ax = axs[row]
    for (lo, hi, col, lab) in ((-1.7, -0.4, '#56B4E9', 'y < -40 mm'), (-0.4, 0.4, '#0072B2', '|y| < 40 mm'), (0.4, 1.7, '#1b2430', 'y > 40 mm')):
        mW = (W >= lo) & (W < hi)
        for axx, y, comp in ((ax[0], f, 'f'), (ax[1], a, 'a')):
            xs_, ys_, es_ = [], [], []
            for a_, b_ in zip(eb[:-1], eb[1:]):
                m = mW & (U >= a_) & (U < b_)
                if m.sum() > 25:
                    yy = y[m]; med = np.median(yy); k = np.abs(yy - med) < 3.5 * 1.4826 * np.median(np.abs(yy - med))
                    xs_.append(100 * U[m].mean()); ys_.append(yy[k].mean()); es_.append(yy[k].std() / np.sqrt(k.sum()))
            axx.errorbar(xs_, ys_, es_, fmt='o', color=col, ms=4.5, label=lab)
            if mW.sum() > 25:
                uu = np.linspace(-1.7, 1.7, 80); wbar = W[mW].mean(); phi = p[3] + p[4] * uu + p[5] * wbar
                axx.plot(100 * uu, (p[0] + p[1] * np.cos(phi)) if comp == 'f' else (p[6] + p[2] * np.sin(phi)), '-', color=col, lw=1.2)
    ax[0].set_ylabel(f'chamber {chn}: f1 of the X strips'); ax[1].set_ylabel(f'chamber {chn}: asymmetry $a_Q$')
    if row == 0:
        ax[0].set_title('Sharing: cosine of the phase', fontsize=10.5); ax[1].set_title('Asymmetry: sine of the same phase', fontsize=10.5)
        ax[0].legend(frameon=False, fontsize=8.5)
    else:
        for axx in ax:
            axx.set_xlabel('x from the center (mm)')
fig.tight_layout()
save(fig, 'phase')

# ---- fig 6: other chambers, predicted against observed coefficients
fig, ax = plt.subplots(1, 3, figsize=(11.2, 3.6), sharey=True)
MK = {'U': 'o', 'W': 's', 'UU': '^', 'UW': 'D', 'WW': 'v'}
for axx, ch in zip(ax, ('A', 'B', 'E')):
    o = R['other'][ch]
    for k in L.NAMES:
        axx.errorbar(100 * o['predicted'][k][0], 100 * o['observed'][k][0], xerr=100 * o['predicted'][k][1], yerr=100 * o['observed'][k][1],
                     fmt=MK[k], color=fs.DET_COLOR.get(ch, fs.MUTED), ms=6, label=k)
    lim = 5.5
    axx.plot([-lim, lim], [-lim, lim], '-', color=fs.LINE, lw=1.0)
    axx.axhline(0, color=fs.GRID, lw=0.8); axx.axvline(0, color=fs.GRID, lw=0.8)
    axx.set_xlim(-3.2, 3.2); axx.set_ylim(-lim, lim)
    axx.set_title(f'chamber {ch}', fontsize=10.5)
    axx.set_xlabel('predicted from the sharing maps (%)')
ax[0].set_ylabel('measured coefficient of ln(v_x / v_y) (%)')
ax[0].legend(frameon=False, fontsize=8, title='term', title_fontsize=8, ncol=2)
fig.tight_layout()
save(fig, 'other_chambers')

# ---- fig 7: drift-time maps in different mountings
Z = np.load(f'{L.WORK}/mountings.npz')
PU, PW = Z['PU'], Z['PW']
PAN = (('bench_A625', 'A, bench 25 June\n(bottom slot, 500 V)'), ('bench_A628', 'A, bench 27-28 June\n(top slot, 1000 V)'), ('nTOF_A_cosmic', 'A, n_TOF\n(beam-off muons)'),
       ('bench_C', 'C, bench 26 June'), ('nTOF_C_cosmic', 'C, n_TOF\n(beam-off muons)'))
fig, ax = plt.subplots(1, 5, figsize=(13.5, 3.1), sharey=True)
for axx, (k, lab) in zip(ax, PAN):
    m = 100 * (Z[k] - Z[k].mean())
    sc = axx.scatter(100 * PU, 100 * PW, c=m, s=13, marker='s', cmap='RdBu_r', vmin=-10, vmax=10, linewidths=0)
    axx.set_aspect('equal'); axx.grid(False); axx.set_title(lab, fontsize=9.5); axx.set_xlabel('x (mm)')
ax[0].set_ylabel('y (mm)')
cb = fig.colorbar(sc, ax=ax, fraction=0.012, pad=0.01)
cb.set_label('drift time relative to its mean (%)', fontsize=8.5)
save(fig, 'mountings')
