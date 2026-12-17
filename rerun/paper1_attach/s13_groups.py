"""s13_groups.py -- what Appendix A3's fig:attach would read under the fixed fit: every gas-fit group of
rerun/sps_gasfit (same groups, same stacks) refitted with the bench template, the 28.6 mm geometric gap and no borrowed
ZS correction.  One (water, O2) per group, t0 and amplitude free per stack; all head-on views, and X and Y separately
where the mount is flat."""
import sys, os, json, argparse, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('PAPER1_ATTACH_DATA', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper1_attach'))
sys.path[:0] = [os.path.join(REPO, 'rerun', 'sps_gasfit')]
import gasfit as G
ST = DATA + '/stacks'; OUT = os.path.join(HERE, 'results')
GAP = float(sys.argv[1]) if len(sys.argv) > 1 else 28.6
ns = argparse.Namespace(stacks=ST, gap=GAP, k=0.0, zs_scale=1.0, sat=False, hx=2, hy=8, raw_eta=False, source='air_merged', zs_win_hi=None, bench_template=True)
G.ARGS = ns; ztab = G.zs_table(ST, ns)
GR = {'beam': (np.arange(1.2, 2.0001, 0.025), np.arange(0, 0.2001, 0.01)), 'co2': (np.arange(1.2, 2.6001, 0.025), np.arange(0, 0.2501, 0.0125))}
OLD = {r['group']: r for r in json.load(open(os.path.join(REPO, 'rerun/sps_gasfit/results/verdict.json')))['table']}
def pmin(x, c):
    i = int(np.argmin(c))
    if i in (0, len(x) - 1): return float(x[i])
    p = np.polyfit(x[i - 1:i + 2], c[i - 1:i + 2], 2); return float(-p[1] / (2 * p[0])) if p[0] > 0 else float(x[i])
res = {}
print(f'gap {GAP} mm, bench template, no ZS correction')
print(f"{'group':18s} {'views':6s} n   water   O2 ppm   chi2/npts   | old fit (27.9 mm, fitted shaper, ZS corr): water  O2")
for g in ('co2_run55', 'co2_run56', 'co2_run57', 'co2_run59', 'cf4_run62_ladder', 'cf4_run63_ladder', 'cf4_run63_flat', 'cf4_run71_raw'):
    spec = G.GROUPS[g]; Mo = G.Model(spec['gas'], 'air_merged', GAP, 0.0); W, A = GR[spec['gas']]
    data = G.group_data(ST, spec['keys'], ns, ztab)
    cache = {}
    def chi_of(d):
        k = (d['key'], d['view'])
        if k not in cache:
            cache[k] = np.array([[G.fit_stack(d['t'], d['y'], d['e'], Mo.current((w, a), Mo.E(d)), None, None)[0] for a in A] for w in W])
        return cache[k]
    res[g] = {}
    for sel in ('xy', 'x', 'y'):
        ds = [d for d in data if d['view'] in sel]
        if not ds or (sel != 'xy' and len(ds) == len(data)): continue
        chi = sum(chi_of(d) for d in ds); i, j = np.unravel_index(np.argmin(chi), chi.shape)
        w = pmin(W, chi.min(1)); a = pmin(A, chi[i]); npt = 55 * len(ds)
        edge = (j == len(A) - 1) or i in (0, len(W) - 1)
        res[g][sel] = dict(n_stacks=len(ds), water=w, o2=a * 2095, chi2=float(chi[i, j]), npts=npt, edge=bool(edge))
        o = OLD[g]
        print(f"{g:18s} {sel:6s} {len(ds)}   {w:5.2f}   {a * 2095:5.0f}    {chi[i, j]:6.0f}/{npt}  {'EDGE' if edge else '    '}" + (f"  | {o['water']:.2f}  {o['o2_ppm']:.0f} +- {o['err_o2']:.0f}" if sel == 'xy' else ''))
json.dump(res, open(os.path.join(OUT, f's13_groups_gap{GAP}.json'), 'w'), indent=1)
