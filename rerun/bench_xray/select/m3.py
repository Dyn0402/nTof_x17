"""m3.py <row>... -- the reference tracks (chi2 < 1, 4 clusters per coordinate): yield per 1e5 reference tracks through the fiducial area, and where the reference ray goes for points without a muon in the chamber -> m3_<row>.csv"""
import sys, os, numpy as np, pandas as pd, cuts as C
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'), '/home/dylan/PycharmProjects/nTof_x17/cosmic_bench_analysis']; import find_blobs as F
from M3RefTracking import M3RefTracking
B = [.05, .35, .6, .8, 1.5]
for row in sys.argv[1:]:
    cf = F.config(row); R = M3RefTracking(cf.m3_tracking_dir, chi2_cut=1.0, min_nclus=4); x, y, ev = R.get_xy_positions(cf.DET_PLANE_Z); t = pd.DataFrame(dict(X=np.asarray(x, float), Y=np.asarray(y, float), event_id=np.asarray(ev))).drop_duplicates('event_id').set_index('event_id')
    c, p, r = C.select(row); m = p[p.is_mu & (p.nreg == 1)].set_index('event_id').join(t, how='inner'); A = np.c_[m.X, m.Y, np.ones(len(m))]; K = {}
    for v in 'xy':
        q = m['pos_' + v].to_numpy(); k = np.ones(len(q), bool)
        for _ in range(6): s = np.linalg.lstsq(A[k], q[k], rcond=None)[0]; d = q - A @ s; k = np.abs(d) < max(5 * 1.48 * np.median(np.abs(d[k])), 3)
        K[v] = s; print(row, v, 'fit', s.round(3), 'rms', d[k].std().round(2), 'kept', k.mean().round(2))
    T = np.c_[t.X, t.Y, np.ones(len(t))]; t['px'] = T @ K['x']; t['py'] = T @ K['y']; d = C.load(row); cl = set(C.clean(d).event_id) | (set(t.index) - set(d.event_id)); lim = {v: (m['pos_' + v][m['strip_' + v].between(*w)].min(), m['pos_' + v][m['strip_' + v].between(*w)].max()) for v, w in (('x', C.XF), ('y', C.YF))}; full = {v: (p['pos_' + v].min(), p['pos_' + v].max()) for v in 'xy'}
    t['inside'] = t.px.between(*lim['x']) & t.py.between(*lim['y']); t['board'] = t.px.between(*full['x']) & t.py.between(*full['y']); g = t[t.index.isin(cl)]; n = g.inside.sum(); j = c.set_index('event_id').join(g[['px', 'py', 'inside', 'board']], how='inner'); h = np.histogram(j[j.inside].E, B)[0]
    print(row, 'reference tracks', len(t), 'clean', len(g), 'inside', n, '| points in these events', len(j), 'ray inside', j.inside.sum(), 'per 1e5 inside', [f'{a / n * 1e5:.0f}+-{a ** .5 / n * 1e5:.0f}' for a in h])
    q = j[~j.mu]; u = g[~g.index.isin(r['mu_all'])]; print('   no muon in the chamber: points with a ray', len(q), 'ray inside', q.inside.sum(), 'on the strips', q.board.sum(), 'beyond the strips', (~q.board).sum(), '| rays beyond the strips', (~g.board).sum(), 'points per 1e5 of them', round((~q.board).sum() / max((~g.board).sum(), 1) * 1e5)); j.drop(columns=['prof_x', 'prof_y']).to_csv(C.W + f'/select/m3_{row}.csv')
