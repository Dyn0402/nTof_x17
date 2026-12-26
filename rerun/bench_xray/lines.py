"""EXPLORATORY, NOT QUOTED (referee/FINDINGS.txt: the resolution term sits at its 30 % limit at low voltage and absorbs a smooth component).
lines.py [sample: low (450-485 V, A+B) lowA lowB 490 (Runs 1+2) A all] [rmin mm, default 12]; a muon in the event is required -- the K lines in the charge spectrum of the points: unbinned-like Poisson fit of the simulated line shapes (geant/tables/spectrum_true.csv, unsmeared).
Free: scale k (muon charges per keV x 5.7), resolution sigma/m = sqrt(a^2 + b^2/E) with b fixed to the W/Fano/avalanche term, areas of Ar, steel, Cu, and a flat part. Optional second scale for the lines above 5 keV.
-> $WORK_DATA/nTof_x17/bench_xray/lines_<rows>.csv, fig_lines_<rows>.png"""
import sys, os, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, 'fit'); from peak import good, OUT
from scipy.optimize import minimize
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
rows = [a for a in sys.argv[1:] if a in ('low', 'lowA', 'lowB', '490', 'A', 'all')] or ['low']; rmin = float(([a for a in sys.argv[1:] if a not in ('low', 'lowA', 'lowB', '490', 'A', 'all')] or [12])[0])
S = pd.read_csv('geant/tables/spectrum_true.csv'); EK = S.keV.to_numpy(); G = {'Ar': S['Ar K'], 'steel': S['Cr K'] + S['Fe K'] + S['Ni K'], 'Cu': S['Cu K']}; G = {k: (v / v.sum()).to_numpy() for k, v in G.items()}
P = pd.read_parquet(f'{OUT}/points2_low_pool.parquet'); P = P[P.row.str.match({'low': 'AL|BL', 'lowA': 'AL', 'lowB': 'BL', '490': 'A[12]$', 'A': 'A', 'all': ''}[rows[0]])]; g = P[P[os.environ.get('SEL', 'good0')].astype(bool) & (P.kind == 'pair') & (P.r_mu > rmin)]; m = g.mb.to_numpy(); ed = np.arange(.2, 2.2001, float(os.environ.get('BW', .05))); c = (ed[1:] + ed[:-1]) / 2; h = np.histogram(m, ed)[0]
B = .14                                                                    # sqrt(W (F + f) / E) at 1 keV: 26 eV x (0.2 + ~0.55)
def shape(n, k, a): mu = EK * k / 5.7; s = mu * np.sqrt(a * a + B * B / EK); return (G[n][:, None] * np.exp(-.5 * ((c - mu[:, None]) / s[:, None]) ** 2) / s[:, None]).sum(0) / 2.5066 * (ed[1] - ed[0])
def model(p, two): k2 = p[6] if two else p[0]; return abs(p[2]) * shape('Ar', p[0], p[1]) + abs(p[3]) * shape('steel', k2, p[1]) + abs(p[4]) * shape('Cu', k2, p[1]) + abs(p[5]) / len(c)
def fit(h, two=False, off=()):
    def f(p):
        p = p.copy(); p[[2 + i for i in off]] = 0
        if not (.6 < p[0] < 1.3 and 0 <= p[1] < .3 and (not two or .6 < p[6] < 1.4)): return 1e9
        y = np.maximum(model(p, two), 1e-6); return 2 * (y - h + np.where(h > 0, h * np.log(np.maximum(h, 1e-9) / y), 0)).sum()
    n = h.sum(); return min((minimize(f, [k, .06, n * .3, n * .2, n * .3, n * .2] + ([k2] if two else []), method='Nelder-Mead', options=dict(maxiter=2500, maxfev=2500, adaptive=True)) for k in (.85, .95) for k2 in ((.85, 1.05) if two else (0,))), key=lambda r: r.fun)
rng = np.random.default_rng(2); O = []; nm = ['k', 'a', 'Ar', 'steel', 'Cu', 'flat', 'k2']
for two in (False, True):
    r = fit(h, two); y = model(r.x, two); b = np.array([np.abs(fit(rng.poisson(y), two).x) for _ in range(12)]).std(0); O.append(dict(two=two, n=h.sum(), dev=r.fun, ndf=len(h) - len(r.x), **{f'd_no_{x}': fit(h, two, (i,)).fun - r.fun for i, x in enumerate(('Ar', 'steel', 'Cu'))}, **{q: f'{abs(v):.3f}+-{e:.3f}' for q, v, e in zip(nm, r.x, b)}))
    if not two: R = r
    print(pd.Series(O[-1]).to_string(), '\n', flush=True)
tag = rows[0] + f'_r{rmin:g}'; pd.DataFrame(O).to_csv(os.path.dirname(OUT.rstrip('/')) + f'/lines_{tag}.csv', index=False)
print('spectrum', h); fig, ax = plt.subplots(figsize=(7, 4.4)); ax.errorbar(c, h, np.sqrt(np.maximum(h, 1)), fmt='ko', ms=4, lw=.9, label=f'points next to a muon ({h.sum()})')
for x, two, ls in ((R, False, '-'), (r, True, '--')): ax.plot(c, model(x.x, two), color='#2a6fb0', ls=ls, label='one scale' if not two else 'separate scale for steel and Cu')
for n, i, col in (('Ar', 2, '#c8553d'), ('steel', 3, '.45'), ('Cu', 4, '#d99a2b')): ax.plot(c, abs(R.x[i]) * shape(n, R.x[0], R.x[1]), color=col, ls=':', label=n)
ax.set(xlabel='charge / local median muon charge', ylabel=f'points per {ed[1]-ed[0]:.2g}', ylim=(0, None)); ax.legend(frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(os.path.dirname(OUT.rstrip('/')) + f'/fig_lines_{tag}.png', dpi=130)
