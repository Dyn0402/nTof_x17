"""points2.py <row ...> -- points2_<row>.parquet from the refit with the overdrive-safe treatment (refit.py drop+T loose) and the muon charges of the same treatment (muons2_<row>)
bx, by = 2 q_v / G (charge of each view in local median muon charges); mb = recommended: mean of bx and by weighted with 1/s^2, s = 0.05 for an unclipped view, 0.22 (x) and 0.15 (y) for a clipped one (railtest2.py, rail at half of the peak); mb_err
G = median muon of the row x file x cell; the cell map (50 mm) comes from all rows of the same chamber and mounting. Only pairs (separate cluster in both views)."""
from compare import *
from gainmap import model, G as Gf
import glob
CH = {'A': ['A1', 'A2'], 'B': ['B'] + [f'BL{v}' for v in range(450, 490, 5)]}
def mu(r):
    f = f'{OUT}/muons2_{r}.parquet'; f = f if os.path.exists(f) else f'{OUT}/muons_{r}.parquet'; m = pd.read_parquet(f, columns=['Qn', 'pm_x', 'pm_y', 'chi2_x', 'chi2_y', 'asym', 'file', 'clip_x', 'clip_y', 'path']); return m
def make(rows):
    MAP = {}; O = []
    for r in rows:
        c = r[0]
        if c not in MAP: MAP[c] = model(pd.concat([mu(q).assign(row=q, l=1) .assign(Qn=lambda d: d.Qn / d.Qn.median(), file=lambda d: d.row + d.file) for q in CH[c] if os.path.exists(f'{OUT}/muons2_{q}.parquet') or os.path.exists(f'{OUT}/muons_{q}.parquet')]))[2]
        m = mu(r); M, ff, _ = model(m); d = load(r, 'drop+T'); d = d.drop(columns='G'); g = Gf(M, ff, MAP[c], d.p_x, d.p_y, d.file); d['G'] = np.where(np.isfinite(g), g, M); d['bx'] = 2 * d.q_x / d.G; d['by'] = 2 * d.q_y / d.G; cx, cy = d.nclip_x > 0, d.nclip_y > 0
        wx = 1 / np.where(cx, .22, .05) ** 2; wy = 1 / np.where(cy, .15, .05) ** 2; d['mb'] = (wx * d.bx + wy * d.by) / (wx + wy); d['mb_err'] = 1 / np.sqrt(wx + wy); d['sat'] = cx | cy; d['z'] = d.u * wm.CAL.v_drift * 1e-3 if wm.CAL else np.nan; d['good0'] = good0(d); d['good'] = d.good0 & (d.asym.abs() < .2); d['row'] = r; d['M'] = M; d['n_mu'] = len(m)
        d.to_parquet(f'{OUT}/points2_{r}.parquet'); O.append(d)
    return pd.concat(O)
if __name__ == '__main__':
    for r in sys.argv[1:]: use(r); d = make([r]); m = mu(r); print(r, 'M %.0f' % d.M.iloc[0], 'muons', len(m), 'clip x/y %.3f %.3f' % (m.clip_x.mean(), m.clip_y.mean()), 'pairs', len(d), 'good0', d.good0.sum(), 'good', d.good.sum())
