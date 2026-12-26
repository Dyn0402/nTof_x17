"""gainmap.py <row> -- local muon charge Qn (path-normalised) in cells x file -> gain_<row>.csv, and adds to points_<row>.parquet: G (local median), m = Q / G, and Qb, mb = Qb / G:
the recommended charge (clipping bias corrected; for a point hidden under the muon in one view, twice the charge of the clean view).
G(x, y, file) = median(Qn) of the row x cell factor (50 mm cells, >= 25 muons, shrunk to 1 by n / (n + 20)) x file factor. All muons enter, clipped ones with their censored charge: the median needs only that they lie above it."""
from ptlib import *
import pandas as pd
CELL = 50.
def model(m):
    m = m[(m.chi2_x < 200) & (m.chi2_y < 200) & (m.asym.abs() < .3)].copy(); M = m.Qn.median(); m['l'] = np.log(m.Qn / M); m['ix'] = np.floor(m.pm_x / CELL); m['iy'] = np.floor(m.pm_y / CELL)
    ff = m.groupby('file').l.median(); m['l2'] = m.l - m.file.map(ff); g = m.groupby(['ix', 'iy']).l2.agg(['median', 'size', 'std']); g['f'] = g['median'] * g['size'] / (g['size'] + 20) * (g['size'] >= 10); return M, ff, g
def G(M, ff, g, x, y, f): return M * np.exp(pd.Series(f).map(ff).fillna(0).to_numpy() + pd.MultiIndex.from_arrays([np.floor(np.asarray(x) / CELL), np.floor(np.asarray(y) / CELL)]).map(g.f).to_numpy(float))
if __name__ == '__main__':
    for row in sys.argv[1:]:
        # Runs 1 and 2 are the same mounting and voltages, back to back: one cell map from both, file factors of each run
        rd = lambda r: pd.read_parquet(f'{OUT}/muons_{r}.parquet').assign(row=r); L = [r for r in (('A1', 'A2') if row in ('A1', 'A2') else (row,)) if os.path.exists(f'{OUT}/muons_{r}.parquet')]
        m = rd(row); M, ff, g = model(m)
        if len(L) > 1:
            b = pd.concat([x.assign(Qn=x.Qn / x.Qn.median(), file=x.row + x.file) for x in map(rd, L)]); g = model(b)[2]
        g.to_csv(f'{OUT}/gain_{row}.csv'); p = pd.read_parquet(f'{OUT}/points_{row}.parquet'); q = G(M, ff, g, p.p_x, p.p_y, p.file); p['G'] = np.where(np.isfinite(q), q, M); p['m'] = p.Q / p.G
        cx = p.q_x / (1 - .16 * p.fclip_x ** 2); cy = p.q_y / (1 - .04 * p.fclip_y)        # clipping bias of the fit, from railtest.py on Run 1 (recorded pulses, artificial rail)
        p['Qb'] = np.where(p.kind == 'x', 2 * cx, np.where(p.kind == 'y', 2 * cy, cx + cy)); p['mb'] = p.Qb / p.G; p.to_parquet(f'{OUT}/points_{row}.parquet')
        n = len(m); print(row, 'muons', n, 'M %.0f +- %.0f' % (M, 1.25 * m.Qn.std() / n ** .5 if 0 else (m.Qn.quantile(.6) - m.Qn.quantile(.4)) / .2 * .5 / n ** .5), 'cells', len(g), 'cell factor p10/p50/p90', np.exp(g.f[g['size'] >= 25].quantile([.1, .5, .9])).round(3).tolist(), 'files', np.exp(ff).round(3).to_dict())
        h = m[~m.dead_x & ~m.dead_y]; print('   clip share x/y', h.clip_x.mean().round(3), h.clip_y.mean().round(3), 'clipped below median', (h[(h.clip_x | h.clip_y)].Qn < M).mean().round(3))
