"""xonly.py <row> -- point-like X regions whose Y partner is not separate (merged with the muon): X charge alone in units of the muon X charge, against the paired ones"""
import sys, numpy as np, pandas as pd, cuts as C
def xonly(row):
    c, p, r = C.select(row); d = C.load(row); g = C.clean(d); mu = p[p.is_mu & (p.nreg == 1)]; Mx, My = mu.qr_x.median(), mu.qr_y.median(); n = g[g.q > C.QMIN].groupby(['event_id', 'view']).size().groupby('event_id').max()
    a = g[(g['view'] == 'x') & (g.q > C.QMIN) & (g.rs < C.RSX) & g.strip.between(*C.XF)].copy(); a['rtp'] = a.rtu.fillna(a.rt); a = a[a.rtp.between(C.RT_LO, C.RT_PT) & (a.event_id.map(n) <= C.NREG) & a.event_id.isin(r['mu_all'])]
    key = set(zip(p.event_id, p.strip_x)); a = a[[k not in key for k in zip(a.event_id, a.strip)]]; b = g[(g['view'] == 'y') & (g.q > C.QMIN)].groupby('event_id').agg(ymin=('strip', 'min'), ymax=('strip', 'max'), nyr=('q', 'size')); a = a.join(b, on='event_id'); a['Ex'] = a.qr / Mx; c['Ex'], c['Ey'] = c.qr_x / Mx, c.qr_y / My
    m = d[(d['view'] == 'x') & (d.rt > C.RT_MU)].sort_values('q', ascending=False).drop_duplicates('event_id').set_index('event_id').strip; a['ds_mu'] = (a.strip - a.event_id.map(m)).abs(); return a, c
if __name__ == '__main__':
    e = np.arange(0, 2.05, .1)
    for row in sys.argv[1:]:
        a, c = xonly(row); k = c.mu; print(row, 'paired: Ex', np.histogram(c[k].Ex, e)[0], 'Ey', np.histogram(c[k].Ey, e)[0]); print(' X only', len(a), 'one y region', (a.nyr == 1).sum(), 'Ex', np.histogram(a.Ex, e)[0])
        for s in (0, 1): z = a[a.split == s]; print('  split', s, len(z), np.histogram(z.Ex, e)[0], 'strips to muon', np.histogram(z.ds_mu, np.arange(0, 100, 8))[0])
        z = a[(a.split == 0) & (a.ds_mu > 6)]; z.drop(columns='prof').to_csv(C.W + f'/select/xonly_{row}.csv', index=False)
