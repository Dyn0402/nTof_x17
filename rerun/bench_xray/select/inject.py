"""inject.py plan|run|score -- efficiency of the selection: recorded points (Run 1, separate from the muon in both views) added to other Run 1 single-muon events at a random place 0-120 mm from the muon,
the ADC range kept (clipping at 4095), then the whole chain find2 + cuts.  -> inj_plan.parquet, clusters2_INJ.parquet, inj_eff.csv"""
import os, sys, numpy as np, pandas as pd; from concurrent.futures import ProcessPoolExecutor
import cuts as C, find2, find_blobs as F, wft.io as io
O = C.W + '/select/'
def plan():
    c, p, r = C.select('A1'); d = c[(c.split_x == 0) & (c.split_y == 0) & ((c.r > 25) | ~c.mu)].reset_index(drop=True); D = {}
    import sheet; W = sheet.waves(d.assign(row='A1'))
    for i, q in d.iterrows():
        for v in 'xy': s = int(round(q['strip_' + v])); w = W[('A1', q.file, q.event_id, v)][max(s - 7, 0):s + 8]; D[f'{i}{v}'] = w if w.shape[0] == 15 else None
    d['ok'] = [D[f'{i}x'] is not None and D[f'{i}y'] is not None for i in d.index]; np.savez(O + 'inj_donor.npz', **{k: w for k, w in D.items() if w is not None}); d.drop(columns=['prof_x', 'prof_y']).to_parquet(O + 'inj_donor.parquet')
    h = p[p.is_mu & (p.nreg == 1)]; h = h[~h.event_id.isin(c.event_id)].sample(9000, random_state=11); rng = np.random.default_rng(3); n = len(h); rr = rng.uniform(0, 120, n) / .78; a = rng.uniform(0, 2 * np.pi, n)
    t = pd.DataFrame(dict(file=h.file.to_numpy(), event_id=h.event_id.to_numpy(), donor=rng.choice(d.index[d.ok], n), mx=h.strip_x.to_numpy(), my=h.strip_y.to_numpy())); t['sx'] = np.round(t.mx + rr * np.cos(a)); t['sy'] = np.round(t.my + rr * np.sin(a)); t['r'] = rr * .78
    t = t[t.sx.between(C.XF[0], C.XF[1]) & t.sy.between(C.YF[0], C.YF[1])]; t.to_parquet(O + 'inj_plan.parquet'); print('donors', d.ok.sum(), 'hosts', len(t))
class Inj(io.FeuReader):
    def iter_events(self, wanted=None, with_raw=True):
        v = 'x' if self.path.endswith('_07.root') else 'y'; t = pd.read_parquet(O + 'inj_plan.parquet'); t = t[t.file == self.path[-11:-8]].set_index('event_id'); D = np.load(O + 'inj_donor.npz')
        for ev, ft, W, raw in super().iter_events(set(wanted) & set(t.index.tolist()), with_raw=True):
            q = t.loc[ev]; w = D[f'{int(q.donor)}{v}']; s0 = int(q['s' + v]) - 7; W = W.copy(); raw = raw.astype(float)
            for k in range(15):
                s = s0 + k
                if 0 <= s < 512: ch = self.order[s]; add = np.minimum(w[k], 4095 - raw[ch]); W[ch] += add; raw[ch] += add
            yield ev, ft, W, raw
def job(a):
    pm = io.strip_position_map(F.config('A1'))[a[2]]; o = np.argsort(pm); Inj.order = o[np.isfinite(pm[o])]; io.FeuReader = Inj; return find2.job(a)
def run():
    import uproot; c = F.config('A1'); J = []
    for feu, v in ((c.MX17_FEU_X, 'x'), (c.MX17_FEU_Y, 'y')):
        for p in io.subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, feu): n = uproot.open(p)['nt'].num_entries; J += [('A1', p, feu, v, i, min(i + 2000, n)) for i in range(0, n, 2000)]
    with ProcessPoolExecutor(5) as ex: pd.concat(ex.map(job, J), ignore_index=True).to_parquet(O + 'clusters2_INJ.parquet')
def score():
    t = pd.read_parquet(O + 'inj_plan.parquet'); d = C.load('INJ'); r = C.refs(C.load('A1')); p = C.pairs(d, r); c = p[p.point]; dn = pd.read_parquet(O + 'inj_donor.parquet'); t['E'] = t.donor.map(dn.E); t['sat'] = t.donor.map(dn.sat)
    m = t.merge(c[['event_id', 'strip_x', 'strip_y', 'E']].rename(columns={'E': 'Ef'}), on='event_id', how='left'); m['hit'] = (m.strip_x - m.sx).abs().lt(3) & (m.strip_y - m.sy).abs().lt(3); t['hit'] = m.groupby('event_id').hit.any().reindex(t.event_id).to_numpy(); g = m[m.hit].drop_duplicates('event_id').set_index('event_id'); t['ratio'] = t.event_id.map(g.Ef) / t.E
    b = pd.cut(t.r, [0, 3, 6, 10, 15, 20, 30, 45, 60, 90, 120]); e = pd.cut(t.E, [0, .25, .35, .6, .8, 1.5]); tab = t.groupby([b, e], observed=False).hit.agg(['mean', 'size']); print(tab['mean'].unstack().round(2).to_string()); print(t.groupby(b, observed=False).agg(eff=('hit', 'mean'), n=('hit', 'size'), ratio=('ratio', 'median')).round(3).to_string())
    print('ratio 16/50/84 %, r > 20:', t[t.r > 20].ratio.quantile([.16, .5, .84]).round(3).tolist(), ' r < 20:', t[t.r < 20].ratio.quantile([.16, .5, .84]).round(3).tolist()); tab.reset_index().astype({'r': str, 'E': str}).to_csv(O + 'inj_eff.csv', index=False); t.to_parquet(O + 'inj_scored.parquet')
if __name__ == '__main__': [globals()[k]() for k in sys.argv[1:]]
