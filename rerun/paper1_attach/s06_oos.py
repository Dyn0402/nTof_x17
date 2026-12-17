"""s06_oos.py -- out-of-sample test of the gas model with NO fitted electronics and NO fitted gap:
bench-measured template (gasfit --bench-template arm), geometric gap 28.6 mm (rerun/det4_gap).
Fit (water, O2) on one RAW run71 field (X and Y), then predict the other two fields with only t0 and amplitude free."""
import sys, os, json, argparse, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('PAPER1_ATTACH_DATA', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper1_attach'))
sys.path[:0] = [os.path.join(REPO, 'rerun', 'sps_gasfit')]
import gasfit as G
ST = DATA + '/stacks'
OUT = os.path.join(HERE, 'results')
GAP = float(sys.argv[1]) if len(sys.argv) > 1 else 28.6
ns = argparse.Namespace(stacks=ST, gap=GAP, k=0.0, zs_scale=1.0, sat=False, hx=2, hy=8, raw_eta=False, source='air_merged', zs_win_hi=None, bench_template=True)
G.ARGS = ns; ztab = G.zs_table(ST, ns)
Mo = G.Model('beam', 'air_merged', GAP, 0.0)
W = np.linspace(Mo.G.W.min(), Mo.G.W.max(), 33); A = np.linspace(0, Mo.G.A.max(), 14)
KEYS = ['run71_raw__raw700', 'run71_raw__raw450', 'run71_raw__raw275']
D = {k: G.group_data(ST, [k], ns, ztab) for k in KEYS}
t0 = time.time()
CH = {k: G.grid_scan(Mo, D[k], None, W, A) for k in KEYS}      # chi2 grid per field (X + Y)
print('scan', round(time.time() - t0), 's; grid water', W[[0, -1]], 'air', A[[0, -1]])
m = (G.T >= G.WIN[0]) & (G.T <= G.WIN[1])
def perf(comp, key):
    out = []
    for d in D[key]:
        c, n, mc, q = G.fit_stack(d['t'], d['y'], d['e'], Mo.current(comp, Mo.E(d)), None, d['zsd'])
        res = (d['y'] - mc)[m]
        out.append((d['view'], c, n, 100 * np.sqrt(np.mean(res ** 2)), 100 * np.max(np.abs(res)), mc))
    return out
res = {}
for train in (['run71_raw__raw700'], ['run71_raw__raw450'], ['run71_raw__raw275'], KEYS):
    chi = sum(CH[k] for k in train); i, j = np.unravel_index(np.nanargmin(chi), chi.shape); comp = (W[i], A[j])
    gq = {k: Mo.G(comp[0], comp[1], Mo.E(D[k][0])) for k in KEYS}
    print(f"\ntrained on {[k.split('__')[1] for k in train]}: water {comp[0]:.3f} %, O2 {comp[1] * 2095:.0f} ppm, chi2 {chi[i, j]:.0f}"
          f"  (air edge {j in (0, len(A) - 1)}, water edge {i in (0, len(W) - 1)})")
    for k in KEYS:
        tag = 'TRAIN  ' if k in train else 'PREDICT'
        for v, c, n, rms, mx, mc in perf(comp, k):
            c0 = [p for p in perf((comp[0], 0.0), k) if p[0] == v][0]
            print(f"   {tag} {k.split('__')[1]} {v}: chi2 {c:6.1f}/{n}  rms resid {rms:4.1f} % of plateau (max {mx:4.1f} %)   no-O2 chi2 {c0[1]:7.1f} rms {c0[3]:4.1f} %"
                  f"   [Magboltz v {gq[k]['v']:.2f} um/ns, eta*v {gq[k]['etav'] * 1e3:.3f}/us]")
            res[(tuple(train), k, v)] = mc
np.save(os.path.join(OUT, f's06_oos_gap{GAP}.npy'), dict(res=res, W=W, A=A, CH=CH), allow_pickle=True)
