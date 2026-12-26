"""ana.py -- the numbers and figures of FINDINGS.txt from mu_*/dep_* parquet and the Heed text files -> tables/*.csv, figures/*.png"""
from io_ import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)) + '/'; os.makedirs(H + 'tables', exist_ok=True); os.makedirs(H + 'figures', exist_ok=True); rng = np.random.default_rng(1); CON = 1.5
def mpv(x):
    "most probable value: Gaussian fit to the log of the histogram around the peak (points above 70 % of it)"
    ed = np.arange(1, 15, .1); h = np.histogram(x, ed)[0].astype(float); c = (ed[1:] + ed[:-1]) / 2; s = np.convolve(h, np.ones(7) / 7, 'same'); k = s > .7 * s.max(); a = np.argmax(s); l = a - np.argmax(~k[a::-1]) + 1; r = a + np.argmax(~k[a:]); p = np.polyfit(c[l:r], np.log(np.maximum(h[l:r], 1)), 3, w=np.sqrt(np.maximum(h[l:r], 1))); q = np.linspace(c[l], c[r - 1], 2000); return q[np.polyval(p, q).argmax()]
def st(x, f, n=30): return f(x), np.std([f(rng.choice(x, len(x))) for _ in range(n)])
def lin(k, v):
    s = np.full(len(k), 'continuum', dtype=object); s[(k > 2.9) & (k < 3.25)] = 'Ar K'; s[(k > 5.35) & (k < 5.5) | (k > 5.9) & (k < 6.0)] = 'Cr K'; s[(k > 6.3) & (k < 6.5) | (k > 7.0) & (k < 7.1)] = 'Fe K'; s[(k > 7.4) & (k < 7.55) | (k > 8.2) & (k < 8.35)] = 'Ni K'; s[(k > 7.98) & (k < 8.1) | (k > 8.85) & (k < 8.95)] = 'Cu K'; return s
def grp(v): return np.select([v == 'DriftGas', v.str.startswith('DriftCathode'), v == 'Micromesh', v.str.startswith('PCB') | v.isin(['ResistivePaste', 'AmpGas']), v.str.startswith(('Window', 'GasWindow'))], ['drift gas', 'cathode foil', 'mesh', 'board', 'window side'], 'other')
def samples(p): return [n for n in ('main_s1', 'main_s2', 'main_s3', 'main_s4') if os.path.exists(W + f'dep_{n}.parquet')] if p == 'main' else [p]
def get(p): L = samples(p); return pd.concat([pd.read_parquet(W + f'mu_{n}.parquet') for n in L], ignore_index=True), pd.concat([pd.read_parquet(W + f'dep_{n}.parquet').assign(s=n) for n in L], ignore_index=True), sum(len(pd.read_parquet(W + f'mu_{n}.parquet', columns=['cos'])) for n in L)
if __name__ == '__main__':
    # 1. scale
    m, g, N = get('main'); T = []
    for n, x in (('near: deposits within 5 mm of the muon', m.near), ('total in the gap', m.tot), ('near, no other deposit > 0.5 keV beyond 5 mm', m.near[m.clean])): a = st(x.to_numpy(), np.median); b = st(x.to_numpy(), mpv, 12); T.append((n, 'all angles', len(x), *a, *b, x.mean()))
    L = (m.z1 - m.z0) / m.cos
    for lo, hi in ((28.2, 28.5), (28.5, 29), (29, 29.5), (29.5, 30.5), (30.5, 33)): k = (L > lo) & (L <= hi); x = m.near[k].to_numpy(); T.append(('near', f'path {L[k].mean():.2f} mm', len(x), *st(x, np.median), *st(x, mpv, 12), x.mean()))
    for lo, hi in ((0, 700), (700, 1500), (1500, 4000), (4000, 1e9)): x = m.near[m.pmag.between(lo, hi)].to_numpy(); T.append(('near', f'p {lo}-{hi:.0f} MeV/c', len(x), *st(x, np.median), *st(x, mpv, 12), x.mean()))
    for n in ('nopai', 'flip_s1', 'gap30'):
        if os.path.exists(W + f'mu_{n}.parquet'): x = pd.read_parquet(W + f'mu_{n}.parquet').near.to_numpy(); T.append(('near', n, len(x), *st(x, np.median), *st(x, mpv, 12), x.mean()))
    h = np.concatenate([np.loadtxt(f) for f in sorted(glob.glob(W + 'heed/mu?.txt'))]); 
    for n, x in (('Heed bare slab, 11 deg, cluster energy (counts energy of electrons that leave)', h[:, 2] / 1e3), ('Heed bare slab, electrons x 26.25 eV', h[:, 1] * 26.25e-3)): T.append((n, 'muon spectrum', len(x), *st(x, np.median), *st(x, mpv, 12), x.mean()))
    T = pd.DataFrame(T, columns='what sample n median median_err mpv mpv_err mean'.split()); T.to_csv(H + 'tables/scale.csv', index=False); print(T.round(3).to_string())
    # 2. conversions
    R = []; C = {}
    for n in ('main', 'flip_s1', 'gap30', 'g4pixe_s1'):
        if not samples(n) or not os.path.exists(W + f'dep_{samples(n)[0]}.parquet'): continue
        _, g, N = get(n); c = g[(g.pdg == 22) & (g.e > CON) & (g.r > 5)].copy(); c['line'] = lin(c.ke.to_numpy(), c.vol); c['from'] = grp(c.vol); c['pixe'] = c.w < .999; C[n] = (c, N)
        def rate(q): return q.w.sum() / N * 1e5, np.sqrt((q.w ** 2).sum()) / N * 1e5
        R += [(n, 'all', 'all', *rate(c), len(c)), (n, 'PIXE off', 'all', *rate(c[~c.pixe]), int((~c.pixe).sum())), (n, 'all, r > 20 mm', 'all', *rate(c[c.r > 20]), 0), (n, 'all, any r', 'all', *rate(g[(g.pdg == 22) & (g.e > CON)]), 0)]
        for l, q in c.groupby('line'): R += [(n, l, 'all', *rate(q), len(q))]; R += [(n, l, f, *rate(z), len(z)) for f, z in q.groupby('from')]
        for l, q in c[~c.pixe].groupby('line'): R += [(n, 'PIXE off: ' + l, 'all', *rate(q), len(q))]
    R = pd.DataFrame(R, columns='sample line origin per1e5 err n'.split()); R.to_csv(H + 'tables/rates.csv', index=False); print(R[(R.per1e5 > .5)].round(2).to_string())
    c, N = C['main']; q = lambda x, w, p: np.interp(p, np.cumsum(w[np.argsort(x)]) / w.sum(), np.sort(x)); D = [(l, *q(z.r.to_numpy(), z.w.to_numpy(), [.16, .5, .84, .95]), *q(z.depth.to_numpy(), z.w.to_numpy(), [.16, .5, .84])) for l, z in list(c.groupby('line')) + [('all', c)]]; D = pd.DataFrame(D, columns='line r16 r50 r84 r95 depth16 depth50 depth84'.split()); D.to_csv(H + 'tables/distance_depth.csv', index=False); print(D.round(1).to_string())
    # 3. compact electrons
    b = g_ = get('main')[1]; b = b[(b.pdg != 22)]; B = []; ed = [1.5, 2.5, 3.5, 5, 6.5, 9, 15, 1000]
    b = b.assign(st=b[['sx', 'sy']].max(axis=1)); cp = (b.st < 1.5) & (b.dz < 6.8); cx = c.assign(st=c[['sx', 'sy']].max(axis=1))
    for n, z in (('electrons r > 5 mm, all', b[b.r > 5]), ('electrons r > 5 mm, compact (rms < 1.5 mm per view, < 6.8 mm in depth)', b[(b.r > 5) & cp]), ('  same, r > 10 mm', b[(b.r > 10) & cp]), ('  same, r > 20 mm', b[(b.r > 20) & cp]), ('  of these from muon in gas', b[(b.r > 5) & cp & (b.vol == 'DriftGas')]), ('electrons r > 5 mm, loose (rms < 3 mm, < 10 mm in depth)', b[(b.r > 5) & (b.st < 3) & (b.dz < 10)]), ('X-rays r > 5 mm', cx), ('X-rays r > 5 mm, compact', cx[(cx.st < 1.5) & (cx.dz < 6.8)]), ('  same, r > 10 mm', cx[(cx.st < 1.5) & (cx.dz < 6.8) & (cx.r > 10)])): h = np.histogram(z.e, ed, weights=z.w)[0] / N * 1e5; B.append((n, z.w[z.e > CON].sum() / N * 1e5, np.sqrt((z.w[z.e > CON] ** 2).sum()) / N * 1e5, *h))
    B = pd.DataFrame(B, columns=['what', 'per1e5 > 1.5 keV', 'err'] + [f'{a}-{z}' for a, z in zip(ed, ed[1:])]); B.to_csv(H + 'tables/compact.csv', index=False); print(B.round(2).to_string())
    e = np.arange(1, 14.01, .1); S = pd.DataFrame({'keV': (e[1:] + e[:-1]) / 2, **{l: np.histogram(z.e, e, weights=z.w)[0] / N * 1e5 for l, z in c.groupby('line')}, 'compact electrons': np.histogram(b[(b.r > 5) & cp].e, e)[0] / N * 1e5}); S.to_csv(H + 'tables/spectrum_true.csv', index=False)
    # figures
    plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False}); col = {'Ar K': '#c8553d', 'Cr K': '#8c8c8c', 'Fe K': '#4d4d4d', 'Ni K': '#b5b5b5', 'Cu K': '#d99a2b', 'continuum': '#2a6fb0'}
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4)); x = np.arange(1, 14, .02); a = ax[0]; tot = 0
    for l in col:
        z = c[c.line == l]; hh, _ = np.histogram(z.e, np.arange(.5, 20, .02), weights=z.w); cc = np.arange(.5, 20, .02)[:-1] + .01; y = sum(h1 * np.exp(-.5 * ((x - e1) / (.12 * np.sqrt(5.9 * e1))) ** 2) / (.12 * np.sqrt(5.9 * e1) * 2.5066) for e1, h1 in zip(cc, hh) if h1 > 0) / N * 1e5; tot = tot + y; a.plot(x, y, color=col[l], label=l)
    z = b[(b.r > 5) & cp]; hh, ee = np.histogram(z.e, np.arange(.5, 20, .1)); y = sum(h1 * np.exp(-.5 * ((x - e1) / (.12 * np.sqrt(5.9 * e1))) ** 2) / (.12 * np.sqrt(5.9 * e1) * 2.5066) for e1, h1 in zip((ee[1:] + ee[:-1]) / 2, hh) if h1) / N * 1e5; a.plot(x, y, 'k:', label='compact electrons'); a.plot(x, tot + y, 'k', lw=1.6, label='sum'); a.set(xlabel='energy [keV], smeared 12 % rms at 5.9 keV', ylabel='per 10$^5$ muons per keV', title='Prediction, r > 5 mm'); a.legend(frameon=False, fontsize=8); a.set_ylim(0)
    for l in ('Ar K', 'Fe K', 'Cu K', 'continuum'): z = c[c.line == l]; ax[1].hist(z.r, np.arange(5, 200, 5), weights=z.w / N * 1e5, histtype='step', color=col[l], label=l); ax[2].hist(z.depth, np.linspace(0, 28.3, 25), weights=z.w / N * 1e5, histtype='step', color=col[l], label=l)
    ax[1].set(xlabel='distance to the muon [mm]', ylabel='per 10$^5$ muons per 5 mm', yscale='log'); ax[2].set(xlabel='height above the mesh [mm]', ylabel='per 10$^5$ muons per bin'); ax[1].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(H + 'figures/fig_prediction.png', dpi=150)
    fig, a = plt.subplots(figsize=(6, 4)); e = np.arange(0, 20, .2); hh = np.histogram(m.near, e, density=True)[0]; a.stairs(hh, e, color='#2a6fb0', label='Geant4 PAI, full chamber'); a.stairs(np.histogram(h := np.concatenate([np.loadtxt(f) for f in sorted(glob.glob(W + 'heed/mu?.txt'))])[:, 1] * 26.25e-3, e, density=True)[0], e, color='#c8553d', label='Heed, bare gas slab'); a.set(xlabel='energy deposited by one muon [keV]', ylabel='density per keV'); a.legend(frameon=False); fig.tight_layout(); fig.savefig(H + 'figures/fig_scale.png', dpi=150)
