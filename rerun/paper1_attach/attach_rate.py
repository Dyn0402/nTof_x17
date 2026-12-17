#!/usr/bin/env python3
"""attach_rate.py -- the technical-report figure behind Paper I Fig. 13 ('attachment_rate'): the model-free loss rate
of the head-on drift column (scratch, 2026-12-17; nothing in the repo is written).

(a) the RAW Ar/CF4 column of chamber E (run71) at three drift fields against the time after the column start, log
    scale, with ONE exponential whose rate is measured at 245 V/cm only; chamber A on the bench for comparison.
(b) the loss rate against the drift field: beam (X and Y views, and their mean), bench rows, a loss per unit time, a
    loss per unit length fixed at 245 V/cm, and the Magboltz attachment rate for two O2 contents.

FROZEN DEFINITIONS (the numbers of the technical-report section; do not tune):
  stack           strip sum X +-2 strips, Y +-8 strips, unsaturated tracks only (gas_stacks.py 'ok' arm), 60 ns samples
  column start    half height of the leading edge of the X stack (3-sample running mean)
  column end      steepest fall of the same stack, when the fall is inside the 3.84 us record (245 V/cm only)
  fit window      [start + 350 ns, end - 300 ns];  when the column leaves the record: [start + 350 ns, 3700 ns]
  loss rate       r = -d ln S / dt from a straight line through ln S in that window; quoted = mean of the X and Y rates
  uncertainty     jackknife over the 20 time-ordered blocks of each run (X and Y lose the same block)
  after-column    mean of the stack in [end + 360 ns, end + 900 ns], in units of the plateau (1080-1260 ns)
  bench           stacks of rc_diffusion.stack (leading-edge aligned, 9-strip sum), start = half height, end = start + T
                  of the bench box fit (paper1_gas fit_v2); window [start + 300 ns, min(end - 300 ns, last common sample
                  - 30 ns)], or end - 250 ns when that leaves less than 200 ns (the 390 V/cm row)
Inputs: s07_rates.json (s07_rates.py), s05_bench.json (s05_bench_slope.py), the stacks, the Magboltz grid.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('PAPER1_ATTACH_DATA', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper1_attach'))
sys.path[:0] = [HERE, os.path.join(REPO, 'papers'), os.path.join(REPO, 'sps_beam_test_26', 'analysis', 'cloud_basics')]
import s02_slope as S
import gasmodel as M
import paper_style as ps
import pandas as pd
T = S.T
GAP = 28.6
FIELD = {700: 700.5 / (GAP / 10), 450: 450.2 / (GAP / 10), 275: 275.0 / (GAP / 10)}       # 245 / 157 / 96 V/cm
COL = {700: ps.GAS['CF4'], 450: '#D55E00', 275: '#7570b3'}


def jk_err(v):
    nb = v.shape[0]; return np.sqrt((nb - 1) / nb * ((v - v.mean(0)) ** 2).sum(0))


def beam(key):
    Z = dict(np.load(os.path.join(S.ST, key + '.npz')))
    yx, jx = S.curves(Z, 'x', 'all', 2); yy, jy = S.curves(Z, 'y', 'all', 8)
    ts, te = S.edges(yx); pm = (T >= ts + 250) & (T <= ts + 450)
    f = lambda p, q: 0.5 * (p / p[pm].mean() + q / q[pm].mean())
    return T - ts, f(yx, yy), jk_err(np.array([f(p, q) for p, q in zip(jx, jy)]))


def main():
    ps.use()
    R = json.load(open(os.path.join(HERE, 'results', 's07_rates.json'))); BJ = json.load(open(os.path.join(HERE, 'results', 's05_bench.json')))
    B = np.load(DATA + '/bench/bench_stacks.npz'); Gb = B['grid']
    fig, axs = ps.fig_for('full', height=2.75, ncols=2, gridspec_kw=dict(width_ratios=[1.15, 1]))
    rows = []
    # (a)
    ax = axs[0]; r700 = R['700']['r']
    for V in (700, 450, 275):
        t, y, e = beam(f'run71_raw__raw{V}'); k = (t > 120) & (t < 3050) & (y > 0.2)
        ax.errorbar(t[k], y[k], e[k], fmt='o', ms=2.2, lw=0.5, color=COL[V], label=f'beam, {FIELD[V]:.0f} V/cm', zorder=3 if V == 700 else 2)
        rows += [dict(panel='a', curve=f'beam {FIELD[V]:.0f} V/cm', x=a_, y=b_, err=c_) for a_, b_, c_ in zip(t[k], y[k], e[k])]
    yb, jb = B['A_700V_y'], B['A_700V_jk']; yy = np.nan_to_num(yb); i = int(np.argmax(yy >= 0.5 * yy.max()))
    ts = np.interp(0.5 * yy.max(), [yy[i - 1], yy[i]], [Gb[i - 1], Gb[i]]); pm = (Gb >= ts + 250) & (Gb <= ts + 450)
    yn = yb / np.nanmean(yb[pm]); en = jk_err(jb / np.nanmean(jb[:, pm], 1)[:, None]); k = (Gb - ts > 250) & (Gb - ts < 850)
    ax.errorbar((Gb - ts)[k][::2], yn[k][::2], en[k][::2], fmt='s', ms=2.2, lw=0.5, color=ps.color('det3'), label='bench, chamber A, 248 V/cm')
    rows += [dict(panel='a', curve='bench A', x=a_, y=b_, err=c_) for a_, b_, c_ in zip((Gb - ts)[k], yn[k], en[k])]
    tt = np.linspace(250, 3050, 40); ax.plot(tt, 1.02 * np.exp(-r700 * 1e-3 * (tt - 350)), '-', color=ps.MODEL, lw=1.1, zorder=5,
                                             label=f'exp($-rt$), $r$ = {r700:.2f} µs$^{{-1}}$, from 245 V/cm')
    ax.set_yscale('log'); ax.set_ylim(0.36, 2.3); ax.set_xlim(0, 3100)
    ax.set_yticks([0.4, 0.5, 0.6, 0.8, 1.0]); ax.set_yticklabels(['0.4', '0.5', '0.6', '0.8', '1']); ax.minorticks_off()
    ax.set_xlabel('time after column start (ns)'); ax.set_ylabel('strip-sum signal (plateau = 1)')
    ax.legend(loc='upper right', fontsize=ps.BASE_PT * 0.72, handlelength=1.4)
    # (b)
    ax = axs[1]
    for V in (700, 450, 275):
        d = R[str(V)]
        ax.errorbar(FIELD[V], d['r'], d['e'], fmt='o', ms=4.5, color=COL[V], zorder=5)
        ax.plot(FIELD[V] - 5, d['rx'], marker='x', ms=3.5, color=COL[V], ls=''); ax.plot(FIELD[V] + 5, d['ry'], marker='+', ms=4.5, color=COL[V], ls='')
        rows.append(dict(panel='b', curve='beam E', x=FIELD[V], y=d['r'], err=d['e'], r_x=d['rx'], r_y=d['ry']))
    for n, d in BJ.items():
        if isinstance(d, dict):
            ax.errorbar(d['field'], d['r'], d['e'], fmt='s' if n.startswith('A_') else 'D', ms=3.2, lw=0.7, color=ps.color('det3') if n.startswith('A_') else ps.color('det4'), zorder=3)
            rows.append(dict(panel='b', curve='bench ' + n, x=d['field'], y=d['r'], err=d['e']))
    mb, eb = BJ['mean_all']; ax.axhspan(mb - eb, mb + eb, color=ps.color('det3'), alpha=0.10, lw=0)
    Gm = M.GasGrid('beam', 'air_merged'); Es = np.linspace(92, 260, 30); vE = np.array([Gm(1.58, 0.1, e)['v'] for e in Es])
    v = np.array([R[str(V)]['r'] for V in (700, 450, 275)]); e = np.array([R[str(V)]['e'] for V in (700, 450, 275)]); rbar = float((v / e ** 2).sum() / (1 / e ** 2).sum())
    from matplotlib.lines import Line2D
    ax.plot(Es, np.full_like(Es, rbar), '-', color=ps.MODEL, lw=1.0)
    ax.plot(Es, r700 * vE / np.interp(FIELD[700], Es, vE), ':', color=ps.MODEL, lw=1.1)
    for ppm, ls in ((170, '--'), (230, '-.')):
        ax.plot(Es, [Gm(1.58, ppm / 2095, x)['etav'] * 1e3 for x in Es], ls, color=ps.MUTED, lw=0.9)
    ax.axhline(0, color=ps.MUTED, lw=0.6); ax.set_xlim(80, 410); ax.set_ylim(-1.0, 0.85); ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4])
    ax.set_xlabel('drift field (V/cm)'); ax.set_ylabel('loss rate (µs$^{-1}$)')
    hm = [Line2D([], [], marker='o', ls='', color=ps.INK, ms=4.5, label='beam, E (× X, + Y)'),
          Line2D([], [], marker='s', ls='', color=ps.color('det3'), ms=3.2, label='bench, A'),
          Line2D([], [], marker='D', ls='', color=ps.color('det4'), ms=3.2, label='bench, E')]
    hl = [Line2D([], [], ls='-', color=ps.MODEL, lw=1.0, label=f'per unit time, {rbar:.2f} µs$^{{-1}}$'),
          Line2D([], [], ls=':', color=ps.MODEL, lw=1.1, label='per unit length'),
          Line2D([], [], ls='--', color=ps.MUTED, lw=0.9, label='Magboltz, 170 ppm O$_2$'),
          Line2D([], [], ls='-.', color=ps.MUTED, lw=0.9, label='Magboltz, 230 ppm O$_2$')]
    l1 = ax.legend(handles=hl, loc='lower left', fontsize=ps.BASE_PT * 0.70, handlelength=1.6)
    ax.add_artist(l1)
    ax.legend(handles=hm, loc='upper right', fontsize=ps.BASE_PT * 0.70, handlelength=1.0)
    ps.panel_labels(axs)
    out = os.path.join(HERE, 'figures', 'attachment_rate')
    ps.save(fig, out, data=pd.DataFrame(rows))
    print('wrote', out + '.pdf', ' common rate', round(rbar, 3))


if __name__ == '__main__':
    main()
