"""compare.py <row,row> <mode ...> -- reference-free comparison of the clipping treatments: x-y agreement against charge and clipping, dependence on the local gain, unclipped points. No spectrum is shown above m = 0.65. Cuts: peak.good() without the asymmetry cut, r_mu > 12 mm not required."""
from ptlib import *
import pandas as pd
def load(row, mode):
    d = pd.read_parquet(f'{OUT}/refit_{row}_{mode}.parquet'); p = pd.read_parquet(f'{OUT}/points_{row}.parquet'); p = p[p.kind == 'pair'].copy(); p['id'] = p.p_x; k = ['nstr', 'r_mu', 'dead_x', 'dead_y', 'G', 'kind', 'joint_x', 'joint_y']
    if 'G' not in p: p['G'] = np.nan          # set in points2.py
    d = d.merge(p[['event_id', 'file', 'id'] + k].drop_duplicates(['event_id', 'file', 'id']), on=['event_id', 'file', 'id']); d['u'] = (d.u_x + d.u_y) / 2; d['asym'] = (d.q_x - d.q_y) / (d.q_x + d.q_y); d['bx'] = 2 * d.q_x / d.G; d['by'] = 2 * d.q_y / d.G; return d
def good0(p, r=6):
    Y = 398.58 / 512; return (p.st2f_x < .5) & (p.slf_x < 40) & (p.st2f_y < .6) & (p.slf_y < 60) & (p.nstr < 90) & p.u.between(-40, 900) & (p.u_x - p.u_y).abs().lt(60) & p.p_x.between(8 * Y, 503 * Y) & p.p_y.between(32 * Y, 474 * Y) & ~(p.r_mu < r) & ~p.dead_x & ~p.dead_y
S = lambda x: (x.quantile(.84) - x.quantile(.16)) / 2
if __name__ == '__main__':
    for mode in sys.argv[2:]:
        d = pd.concat([load(r, mode) for r in sys.argv[1].split(',')]); g = d[good0(d)].copy(); g['L'] = np.log(g.bx / g.by); g['mm'] = np.sqrt(g.bx * g.by); g['mn'] = g[['bx', 'by']].min(axis=1); n = (g.nclip_x > 0) * 1 + (g.nclip_y > 0) * 2; print(f'\n== {mode}: {len(g)} points; |asym|<.2: {(g.asym.abs() < .2).mean():.2f}')
        t = g.groupby(pd.cut(g.by, [.2, .4, .6, .8, 1, 1.2, 1.6, 3]), observed=True).agg(n=('L', 'size'), bx=('bx', 'median'), by=('by', 'median'), sL=('L', S), a=('asym', lambda x: (x.abs() < .2).mean())); print(t.round(3).to_string())
        t = g.groupby(pd.cut(g.bx, [.2, .4, .6, .8, 1, 1.2, 1.6, 3]), observed=True).agg(n=('L', 'size'), bx=('bx', 'median'), by=('by', 'median')); print(t.round(3).to_string())
        t = g.groupby(n.map({0: 'none', 1: 'x only', 2: 'y only', 3: 'both'})).agg(n=('L', 'size'), L=('L', 'median'), sL=('L', S)); print(t.round(3).to_string())
        f = np.maximum(g.nclipstrip_x, g.nclipstrip_y); print('by clipped strips (max of views)', g.groupby(f).L.agg(['size', 'median', S]).round(3).values.tolist())
        h = g[(g.mm > .65) & (g.mm < 2)]; q = pd.qcut(h.G, 3, labels=False); print('m > .65: by G tercile  x', h.bx.groupby(q).median().round(3).tolist(), 'y', h.by.groupby(q).median().round(3).tolist(), 'n', len(h), 'rank corr(G, by) %.2f bx %.2f' % (h.G.corr(h.by, method='spearman'), h.G.corr(h.bx, method='spearman')))
        w = g[(n == 0) & g.mm.between(.3, .65)]; print('unclipped .3-.65: n', len(w), 'median bx %.3f by %.3f' % (w.bx.median(), w.by.median()))
