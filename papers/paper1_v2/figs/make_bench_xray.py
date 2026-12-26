#!/usr/bin/env python3
"""make_bench_xray.py [extract] -- technical report, app:xray: one muon with a point-like deposit (both views), and the charge spectrum of the points.
`extract` reads the waveforms and the points table of rerun/bench_xray ($WORK_DATA/nTof_x17/bench_xray) into out/bench_xray_{event.npz,points.csv}; without it the figure is drawn from those two files."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parent / 'out'; sys.path[:0] = [str(R / 'papers'), str(R), str(R / 'rerun/bench_xray/select')]
if 'extract' in sys.argv:
    import cuts as C, sheet
    c = C.select('A1')[0].assign(row='A1'); t = c[c.event_id == 169].head(1); W = sheet.waves(t); q = t.iloc[0]
    np.savez_compressed(OUT / 'bench_xray_event.npz', **{v: W[('A1', q.file, 169, v)] for v in 'xy'}, sx=q.strip_x, sy=q.strip_y, mx=q.mu_strip_x, my=q.mu_strip_y)
    d = pd.read_parquet(f'{C.W}/fit/points2_low_pool.parquet'); d = d[d.good.astype(bool) & (d.kind == 'pair')]; d = d.assign(run=np.where(d.row.isin(['A1', 'A2']), '490 V', 'low V'), muon=d.r_mu > 12)[['run', 'row', 'muon', 'mb']].round(4); d.to_csv(OUT / 'bench_xray_points.csv', index=False)
import paper_style as ps, matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
ps.use(); e = np.load(OUT / 'bench_xray_event.npz'); d = pd.read_csv(OUT / 'bench_xray_points.csv')
fig, ax = plt.subplots(1, 3, figsize=(6.1, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.9]), layout='constrained')
for a, v, l in zip(ax, 'xy', 'ab'):
    s, m = float(e['s' + v]), float(e['m' + v]); im = a.imshow(e[v].T, aspect='auto', origin='lower', cmap='RdBu_r', norm=AsinhNorm(60, vmin=-4000, vmax=4000), extent=(-.5, e[v].shape[0] - .5, -.03, 1.89), interpolation='nearest')
    a.set(xlim=(min(s, m) - 12, max(s, m) + 10), xlabel=f'{v.upper()} strip', title=f'({l}) {v.upper()} view'); a.grid(False); a.annotate('', (s, 1.6), (s, 1.86), arrowprops=dict(arrowstyle='-|>', color=ps.INK, lw=1.2))
ax[0].set_ylabel('time [µs]'); ax[1].set_yticklabels([])
a = ax[2]; ed = np.arange(.15, 2.0, .1); c = (ed[1:] + ed[:-1]) / 2; N = {}
def h(q): return np.histogram(q.mb, ed)[0]
lo, hi, mu = d.run == 'low V', d.run == '490 V', d.muon
y = h(d[lo & mu]); a.errorbar(c, y, np.sqrt(np.maximum(y, 1)), fmt='o', color=ps.INK, ms=3.5, lw=.9, label='450–485 V, A and B', zorder=4)
y4 = h(d[hi & mu]); k = c < .65; a.errorbar(c[k] + .02, y4[k], np.sqrt(np.maximum(y4[k], 1)), fmt='s', mfc='white', color=ps.ACCENT, ms=3.5, lw=.9, label='490 V, A (below 0.65 only)', zorder=3)
y0 = h(d[lo & ~mu]); a.stairs(y0, ed, color=ps.MUTED, lw=1, label='450–485 V, no muon'); top = 1.55 * (max(y.max(), y4[k].max()) + 7)
for x, l in ((.52, 'Ar'), (1.12, 'Fe'), (1.41, 'Cu')): a.axvline(x, ymax=.69, color='.55', ls=':', lw=.9, zorder=1); a.text(x, .7, l, transform=a.get_xaxis_transform(), color='.35', fontsize=8, va='bottom', ha='center')
a.set(title='(c) Charge of the points', xlabel='charge / local median muon charge', ylabel='points per 0.1', ylim=(0, top), xlim=(.1, 2)); a.legend(loc='upper right', borderaxespad=0)
print({f'{r} muon={m}': len(g) for (r, m), g in d.groupby(['run', 'muon'])}, y.tolist(), y4[k].tolist(), y0.tolist()); ps.save(fig, OUT / 'bench_xray')
