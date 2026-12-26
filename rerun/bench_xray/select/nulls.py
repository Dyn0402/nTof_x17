"""nulls.py -- tests on A1 + A2 with the frozen cuts -> select/nulls.txt"""
import numpy as np, pandas as pd, cuts as C
B = [.05, .35, .6, .8, 1.5]; e = np.arange(0, 1.65, .1); L = {r: C.select(r) for r in ('A1', 'A2')}; c = pd.concat([L[r][0].assign(row=r) for r in L], ignore_index=True); m = c[c.mu].copy(); nm = {r: len(L[r][2]['mu_all']) for r in L}; N = sum(nm.values())
H = lambda x, b: np.histogram(x, b)[0]; print('muons', nm, 'points', len(c), 'with muon', len(m))
print('1 rows     ', {r: H(m[m.row == r].E, e).tolist() for r in L}); 
for r in L: print('   per 1e5', r, [f'{k / nm[r] * 1e5:.0f}+-{k ** .5 / nm[r] * 1e5:.0f}' for k in H(m[m.row == r].E, B)])
print('2 view swap: x view of event i with y view of event i+1 (+2, +3)'); tot = np.zeros(len(e) - 1); K = 0
for r in L:
    d = C.load(r); ids = np.sort(C.clean(d).event_id.unique())
    for s in (1, 2, 3): q = C.pairs(d, L[r][2], swap=dict(zip(ids[s:], ids[:-s]))); q = q[q.point]; tot += H(q.E, e); K += len(q)
print('   mispaired points per real event', (tot / 3).round(1).tolist(), 'total', round(K / 3, 1), 'against', len(c))
print('3 no muon in the chamber', (~c.mu).sum(), H(c[~c.mu].E, e).tolist())
print('4 onset X [samples] of points with muon', H(m.t0_x, np.arange(0, 30, 2)).tolist(), 'before the muon onset by >= 2:', (m.t0_x < m.mu_t0_x - 1).sum())
z = np.array([(np.arange(32) * np.clip(p, 0, None)).sum() / np.clip(p, 0, None).sum() for p in m.prof_x]) if len(m) else 0; m['tc'] = m.t_x
for a, b in ((.35, .6), (.6, 1.5)): print('   time centroid, E', a, b, H(m[m.E.between(a, b)].tc, np.arange(5, 27, 2)).tolist())
q = np.sort(m.tc.quantile([1 / 3, 2 / 3])); 
for l, k in (('early (near the mesh)', m.tc < q[0]), ('middle', m.tc.between(*q)), ('late (near the cathode)', m.tc > q[1])): print('5 depth', l, H(m[k].E, e).tolist())
print('6 r [mm]', H(m.r, np.arange(0, 310, 10)).tolist()); print('  dx', H(m.dx, np.arange(-100, 101, 20)).tolist(), 'dy', H(m.dy, np.arange(-100, 101, 20)).tolist())
for a, b in ((.35, .6), (.8, 1.5)): k = m.E.between(a, b); print('  median r, E', a, b, m[k].r.median().round(1), 'n', k.sum())
M = pd.concat([L[r][1][L[r][1].is_mu & (L[r][1].nreg == 1)] for r in L]); mx, my = M.qr_x.median(), M.qr_y.median(); print('7 X charge alone', H(m.qr_x / mx, e).tolist(), 'Y alone', H(m.qr_y / my, e).tolist())
m['h'] = m.event_id % 2; print('8 halves: even', H(m[m.h == 0].E, e).tolist(), 'odd', H(m[m.h == 1].E, e).tolist()); print('  board: x low/high', H(m[m.strip_x < 256].E, e).tolist(), H(m[m.strip_x >= 256].E, e).tolist(), 'y low/high', H(m[m.strip_y < 256].E, e).tolist(), H(m[m.strip_y >= 256].E, e).tolist())
print('9 noise: event strips > 6 sigma quartiles, points', m.nstr.quantile([.25, .5, .75]).tolist(), 'muons', M.nstr.quantile([.25, .5, .75]).tolist()); print('  per file (points / 1e5 muons)', {f'{r}{f}': round(len(g) / (L[r][1][L[r][1].is_mu].file == f).sum() * 1e5) for (r, f), g in m.groupby(['row', 'file'])})
# time since the previous noisy event (discharge)
for r in L:
    d = C.load(r); n = d.groupby('event_id').agg(n=('nstr', 'max'), ts=('ts', 'first'), file=('file', 'first')).sort_values(['file', 'ts']); b = np.where(n.n >= C.NSTR, n.ts, np.nan); n['last'] = pd.Series(b, index=n.index).groupby(n.file).ffill(); dt = (n.ts - n['last']) * 1e-8; mu = dt[dt.index.isin(L[r][2]['mu_all'])]; pt = dt[dt.index.isin(m[m.row == r].event_id)]; print('10 seconds since last noisy event, median', r, 'muons', mu.median().round(1), 'points', pt.median().round(1))
print('11 saturated share by E', {f'{a}-{b}': round(m[m.E.between(a, b)].sat.mean(), 2) for a, b in zip(B, B[1:])}); print('   unsaturated only', H(m[~m.sat].E, e).tolist())
print('12 distance to muon < 20 mm', H(m[m.r < 20].E, e).tolist(), '20-60', H(m[m.r.between(20, 60)].E, e).tolist(), '> 60', H(m[m.r > 60].E, e).tolist())
