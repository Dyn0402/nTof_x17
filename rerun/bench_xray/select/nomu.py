import pandas as pd, numpy as np, cuts as C
for r in ('A1', 'A2'):
    c, p, f = C.select(r); d = C.load(r); n = c[~c.mu]; g = d[d.event_id.isin(n.event_id) & (d.q > C.QMIN)]; o = g[g['view'] == 'x'].merge(n[['event_id', 'strip_x']], on='event_id'); o = o[(o.strip - o.strip_x).abs() > .1]; lone = ~n.event_id.isin(o.event_id); print(r, 'points without a paired muon', len(n), 'nothing else in X', lone.sum(), 'E', np.histogram(n[lone].E, np.arange(0, 1.7, .2))[0], 'other X region: longest rt', np.histogram(o.groupby('event_id').rt.max(), [0, 1.7, 2.6, 3.2, 9])[0])
