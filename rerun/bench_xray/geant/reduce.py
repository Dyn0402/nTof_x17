"""reduce.py <sample> -- per muon: deposit within 5 mm of the muon and total; per event the deposits away from the muon, one row each -> $WORK_DATA/.../geant/{mu,dep}_<sample>.parquet
A deposit is a photon conversion in the drift gas with everything it makes (a fluorescence photon absorbed again within 5 mm is merged), or an electron that no gas-converting photon made,
with its daughters. r = distance to the muon line at the same depth, transverse to z; w = weight (1/B for the biased PIXE)."""
import sys; from io_ import *
for name in sys.argv[1:]:
    d, N = load(name); d['proc'] = d.proc.str.strip('\0'); d['vol'] = d.vol.str.strip('\0'); d = d.sort_values(['ev', 'trk']).reset_index(drop=True); K = d.ev.to_numpy(np.int64) * 100000000 + d.trk; pk = d.ev.to_numpy(np.int64) * 100000000 + d.par; K = K.to_numpy(); pk = pk.to_numpy()
    o = np.argsort(K); j = np.searchsorted(K[o], pk); j = np.where((j < len(K)) & (K[o][np.minimum(j, len(K) - 1)] == pk), o[np.minimum(j, len(K) - 1)], -1)      # row of the parent, -1 = no record
    pdg = d.pdg.to_numpy(); trk = d.trk.to_numpy(); root = np.arange(len(d)); isg = pdg == 22; top = isg | (trk == 1) | (j < 0) | (d.par.to_numpy() <= 1)
    for _ in range(60):
        m = ~top[root]; 
        if not m.any(): break
        root[m] = j[root[m]]
    M = d[d.trk == 1].drop_duplicates('ev').set_index('ev'); q = d.assign(root=root)[trk != 1]; q['we'] = q.e
    for a in 'xyz': q['m' + a] = q.e * q[a]; q['v' + a] = q.e * (q['s' + a * 2] + q[a] ** 2)
    g = q.groupby('root').agg(e=('e', 'sum'), **{c: (c, 'sum') for c in ('mx', 'my', 'mz', 'vx', 'vy', 'vz')}, **{f'{a}0': (f'{a}0', 'min') for a in 'xyz'}, **{f'{a}1': (f'{a}1', 'max') for a in 'xyz'}); g = g[g.e > 0]
    R = d.loc[g.index, ['ev', 'trk', 'par', 'pdg', 'vol', 'proc', 'w', 'ke']]; g = g.join(R)
    for a in 'xyz': g[a] = g['m' + a] / g.e; g['s' + a] = np.sqrt(np.maximum(g['v' + a] / g.e - g[a] ** 2, 0)); g['d' + a] = g[a + '1'] - g[a + '0']
    # merge a fluorescence photon (parent = a converting photon) absorbed again within 5 mm
    k = g.ev.to_numpy(np.int64) * 100000000; me = pd.Series(np.arange(len(g)), index=k + g.trk.to_numpy()); pr = me.reindex(k + g.par.to_numpy()).to_numpy(); X = g[['x', 'y', 'z']].to_numpy(); keep = np.ones(len(g), bool); E = g.e.to_numpy(float).copy(); ph = g.pdg.to_numpy() == 22
    I = np.flatnonzero(ph & np.isfinite(pr)); P = pr[I].astype(int); c = ph[P] & (np.linalg.norm(X[I] - X[P], axis=1) < 5); np.add.at(E, P[c], E[I[c]]); keep[I[c]] = False; g['e'] = E; g = g[keep].copy(); g['fluo'] = ph[keep] & np.isfinite(pr[keep])
    m = M.reindex(g.ev); tx = (m.px / m.pz).to_numpy(); ty = (m.py / m.pz).to_numpy(); g['dxm'] = g.x.to_numpy() - m.x.to_numpy() - tx * (g.z - m.z.to_numpy()); g['dym'] = g.y.to_numpy() - m.y.to_numpy() - ty * (g.z - m.z.to_numpy()); g['r'] = np.hypot(g.dxm, g.dym); g['depth'] = m.z1.to_numpy() - g.z
    g = g.drop(columns=['mx', 'my', 'mz', 'vx', 'vy', 'vz']); one = g[g.w > .999]
    M['cos'] = np.abs(M.pz) / M.pmag; M['near'] = M.e + one[one.r < 5].groupby('ev').e.sum().reindex(M.index).fillna(0); M['tot'] = M.e + one.groupby('ev').e.sum().reindex(M.index).fillna(0)
    M['clean'] = ~M.index.isin(one[(one.r > 5) & (one.e > .5)].ev); M = M[(M.z1 - M.z0) > .95 * (M.z1 - M.z0).max()]
    M[['cos', 'pmag', 'e', 'near', 'tot', 'clean', 'z0', 'z1']].to_parquet(W + f'mu_{name}.parquet'); g[(g.e > .5) & (g.r > 1)].to_parquet(W + f'dep_{name}.parquet'); open(W + f'n_{name}.txt', 'w').write(str(N)); print(name, N, len(M), len(g), 'median near/tot', M.near.median(), M.tot.median())
