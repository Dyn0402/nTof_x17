"""s12_co2.py -- Ar/CO2 (run55, zero-suppressed) under the fixed model (bench template, 28.6 mm): which view, and
with or without the ZS correction borrowed from run71."""
import sys, os, json, argparse, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('PAPER1_ATTACH_DATA', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper1_attach'))
sys.path[:0] = [os.path.join(REPO, 'rerun', 'sps_gasfit')]
import gasfit as G
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ST = DATA + '/stacks'; OUT = os.path.join(HERE, 'results')
GAP = 28.6
ns = argparse.Namespace(stacks=ST, gap=GAP, k=0.0, zs_scale=1.0, sat=False, hx=2, hy=8, raw_eta=False, source='air_merged', zs_win_hi=None, bench_template=True)
G.ARGS = ns; ztab = G.zs_table(ST, ns)
m = (G.T >= G.WIN[0]) & (G.T <= G.WIN[1])
Mo = G.Model('co2', 'air_merged', GAP, 0.0)
W = np.arange(1.2, 2.2001, 0.025); A = np.arange(0, 0.2501, 0.00625)
KEYS = ['run55_flatdrift__d700', 'run55_flatdrift__d600', 'run55_flatdrift__d500', 'run55_flatdrift__d400']
D = {k: {d['view']: d for d in G.group_data(ST, [k], ns, ztab)} for k in KEYS}
def fs(d, comp, zs):
    c, n, mc, q = G.fit_stack(d['t'], d['y'], d['e'], Mo.current(comp, Mo.E(d)), None, d['zsd'] if zs else None)
    return c, n, 100 * np.sqrt(np.mean(((d['y'] - mc)[m]) ** 2)), mc
res = {}
fig, axs = plt.subplots(2, 4, figsize=(20, 8))
col = 0
for v in 'xy':
    for zs in (True, False):
        t0 = time.time()
        d7 = D[KEYS[0]][v]
        chi = np.array([[fs(d7, (w, a), zs)[0] for a in A] for w in W])
        i, j = np.unravel_index(np.argmin(chi), chi.shape); w7 = W[i]
        rest = [D[k][v] for k in KEYS[1:]]
        cl = np.array([sum(fs(d, (w7, a), zs)[0] for d in rest) for a in A]); jo = int(np.argmin(cl))
        call = chi[i] + cl; ja = int(np.argmin(call))
        print(f'view {v}, ZS correction {zs}: d700 alone water {w7:.3f} O2 {A[j] * 2095:.0f} ppm (chi2 {chi[i, j]:.0f}/55);  O2 from d600/500/400 at that water: {A[jo] * 2095:.0f} ppm'
              f' (chi2 {cl[jo]:.0f}/165);  all four: {A[ja] * 2095:.0f} ppm   [{time.time() - t0:.0f} s]  edge {jo == len(A) - 1}')
        ax = axs[0 if v == 'x' else 1, (0 if zs else 2)]; ax2 = axs[0 if v == 'x' else 1, (1 if zs else 3)]
        for lab, comp, st in (('d700-only fit', (w7, A[j]), '-'), ('prediction (O2 from other fields)', (w7, A[jo]), '--'), ('no O2', (w7, 0.0), ':')):
            c, n, rms, mc = fs(d7, comp, zs)
            print(f'      d700 {lab:34s} O2 {comp[1] * 2095:4.0f}: chi2 {c:7.1f}/{n} rms {rms:5.1f} %')
            ax.plot(d7['t'], mc, st, label=f'{lab} {comp[1] * 2095:.0f} ppm, rms {rms:.1f}%')
            res[f'{v}_{zs}_{lab}'] = dict(water=float(comp[0]), air=float(comp[1]), chi2=float(c), rms=float(rms))
        ax.errorbar(d7['t'], d7['y'], d7['e'], fmt='k.', ms=4); ax.set_title(f'd700 {v}  ZS corr {zs}'); ax.legend(fontsize=7); ax.set_ylim(-0.1, 1.3)
        d4 = D[KEYS[3]][v]
        for lab, comp, st in (('O2 from d600/500/400', (w7, A[jo]), '--'), ('no O2', (w7, 0.0), ':')):
            c, n, rms, mc = fs(d4, comp, zs); ax2.plot(d4['t'], mc, st, label=f'{lab}, rms {rms:.1f}%')
        ax2.errorbar(d4['t'], d4['y'], d4['e'], fmt='k.', ms=4); ax2.set_title(f'd400 {v}  ZS corr {zs}'); ax2.legend(fontsize=7); ax2.set_ylim(-0.1, 1.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 's12_co2.png'), dpi=65)
json.dump(res, open(os.path.join(OUT, 's12_co2.json'), 'w'), indent=1)
