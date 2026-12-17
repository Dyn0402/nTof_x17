"""s11_explore.py -- explore the fixed fit for Fig. 13 v2: bench template, geometric gap 28.6 mm.
CF4: water from the 245 V/cm column, O2 from the 157 and 96 V/cm columns.  CO2: variants (view, ZS correction)."""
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
def scan(Mo, data, W, A, zs=True):
    chi = np.zeros((len(W), len(A)))
    for i, w in enumerate(W):
        for j, a in enumerate(A):
            chi[i, j] = sum(G.fit_stack(d['t'], d['y'], d['e'], Mo.current((w, a), Mo.E(d)), None, d['zsd'] if zs else None)[0] for d in data)
    return chi
def perf(Mo, comp, d, zs=True):
    c, n, mc, q = G.fit_stack(d['t'], d['y'], d['e'], Mo.current(comp, Mo.E(d)), None, d['zsd'] if zs else None)
    r = (d['y'] - mc)[m]
    return c, n, 100 * np.sqrt(np.mean(r ** 2)), mc
# ---------------- CF4
Mo = G.Model('beam', 'air_merged', GAP, 0.0)
W = np.arange(1.30, 1.9001, 0.0125); A = np.arange(0, 0.2001, 0.005)
D = {k: G.group_data(ST, [f'run71_raw__raw{k}'], ns, ztab) for k in (700, 450, 275)}
t0 = time.time(); c700 = scan(Mo, D[700], W, A); print('scan 700', round(time.time() - t0), 's')
i, j = np.unravel_index(np.argmin(c700), c700.shape); w245 = W[i]
print(f'245 V/cm alone: water {W[i]:.4f}, O2 {A[j] * 2095:.0f} ppm, chi2 {c700[i, j]:.1f}; profile water(min over O2):',
      [(round(W[k], 3), round(c700[k].min(), 1)) for k in range(max(i - 3, 0), min(i + 4, len(W)))])
clo = scan(Mo, D[450] + D[275], [w245], A)[0]; jo = int(np.argmin(clo)); a_pred = A[jo]
print(f'O2 from 157 + 96 V/cm at water {w245:.4f}: {a_pred * 2095:.0f} ppm (chi2 {clo[jo]:.1f}); chi2(O2):', [(round(A[k] * 2095), round(clo[k])) for k in range(0, len(A), 4)])
c450 = scan(Mo, D[450], [w245], A)[0]; c275 = scan(Mo, D[275], [w245], A)[0]; c7 = c700[i]
print(f'O2 per field at that water: 245: {A[np.argmin(c7)] * 2095:.0f}, 157: {A[np.argmin(c450)] * 2095:.0f}, 96: {A[np.argmin(c275)] * 2095:.0f}; all three jointly: {A[np.argmin(c7 + c450 + c275)] * 2095:.0f}')
for lab, comp in (('PREDICTION (O2 from 157+96)', (w245, a_pred)), ('245-only fit', (W[i], A[j])), ('joint O2', (w245, A[np.argmin(c7 + c450 + c275)])), ('no O2', (w245, 0.0))):
    for k in (700, 450, 275):
        for d in D[k]:
            c, n, rms, mc = perf(Mo, comp, d)
            print(f'   {lab:28s} raw{k} {d["view"]}: chi2 {c:7.1f}/{n}  rms {rms:4.1f} %')
json.dump(dict(w245=float(w245), a_pred=float(a_pred), a_245=float(A[j]), a_joint=float(A[np.argmin(c7 + c450 + c275)])), open(os.path.join(OUT, 's11_cf4.json'), 'w'))
