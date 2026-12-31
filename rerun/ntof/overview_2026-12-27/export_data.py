"""export_data.py -- reduced tables behind the overview page -> data/*.json. Reads the work folders of rounds 1 and 2 (ucla disk) and tables of this repo; run once, make_page.py needs only data/.
STATE OF 27 DECEMBER. Do not rerun it for the present page: it would write pulls, opening and separation back to data/ (now in data/old/, not on the page)
and overwrite efficiency.json, which export_30dec.py makes from the 30 December table."""
import sys, json, os, numpy as np, pandas as pd
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); O = os.path.join(R, 'overview_2026-12-27/data/')
W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/holistic/'
def out(n, d): json.dump(d, open(O + n + '.json', 'w'), indent=0); print(n, os.path.getsize(O + n + '.json'))
r = lambda x, k=4: [None if not np.isfinite(v) else float(f'{v:.{k}g}') for v in np.asarray(x, float)]
# 1. trigger rate against time: the data, the fitted parts and the prediction of holistic/yields/model.py (its main block, without the files it writes)
os.chdir(W + 'yields'); sys.path.insert(0, W + 'yields')
import model as M
y, e, Q, nb = M.hist(lambda T: np.ones(len(T), bool), None, M.b, None); y, e = y / Q, e / Q; cos = M.COS * M.w * 1e-3 * nb / Q
B_, _, _, _ = M.fit(y, e, cos); A, x = B_[3], B_[2]
G = pd.read_csv(W + 'yields/absg4.csv'); G = G[G.edge_scale == 1].set_index('src'); al = G.loc['captures capsule Al', 'total'] + G.loc['captures elsewhere in the model', 'total']
S0 = M.shape(M.b, .5); S0 = S0 / S0.sum()
out('rate', dict(lo=r(M.b[:-1]), hi=r(M.b[1:]), t=r(M.m), data=r(y / M.w), err=r(e / M.w), b12=r(x[2] * A[:, 2] / M.w), cap=r((x[0] * A[:, 0] + x[1] * A[:, 1]) / M.w), cos=r(cos / M.w), g4cap=r(al * S0 / M.w), n_b12=float(x[2]), n_cap=float(x[0] + x[1]), n_g4=float(al)))
# 2. energies of the point-like second tracks
b = pd.read_parquet(W + 'close/blobs.parquet'); b = b[(b['sample'] == 'beam') & (b.s < 100)]; ed = np.arange(1.5, 14.01, .25)
print(b.arm.value_counts()); out('points', dict(edges=r(ed), **{a: np.histogram(b[b.arm == a].E, ed)[0].tolist() for a in 'AC'}))
# 3. height profile of the source, unfolded
p = pd.read_csv('/media/dylan/data/x17/sept26_prelim/capsule_b12/profile.csv'); c = [k for k in p.columns if k.startswith('s-') or (k[0] == 's' and k[1:].lstrip('-').isdigit())]
print(p[['arm', 'window', 'mean']]); out('height', dict(y=[float(k[1:]) for k in c], rows=[dict(arm=q.arm, window=q.window, s=r(q[c].astype(float))) for _, q in p.iterrows()]))
# 4. tables of the repo
H = R + '/holistic2/roles/'
t = pd.read_csv(R + '/pass2/pair_deficit/results/cap.csv'); t = t[t.sel == 'all']; out('secondfrac', {a: dict(lo=r(q.lo), hi=r(q.hi), f=r(q.f), e=r(q.ferr), b12=r(q.beta)) for a, q in t.groupby('arm')})
s = pd.read_csv(H + 'geant/second_10.9_7.csv'); s = s[s.model == 'normal']; out('separation', {a: {k: r(q[k]) for k in ('lo', 'hi', 'data', 'data_err', 'expected', 'exp_err')} for a, q in s.groupby('arm')})
m = pd.read_csv(H + 'redo/two/model_new_10.9_7.csv'); m['g'] = np.where(m.pair == 'AC', 'AC', 'other'); K = ['data', 'displaced', 'cosmic', 'crossing', 'two_e', 'exp']
g = m.groupby('lo')[K].sum(); g['e'] = np.sqrt(m.assign(v=m.e_exp**2 - (.25 * m.two_e)**2).groupby('lo').v.sum().clip(lower=0) + (.25 * g.two_e)**2); print(g.sum()); out('opening', dict(lo=r(g.index), **{k: r(g[k]) for k in K + ['e']}))
q = pd.read_csv(R + '/pass2/r5/cal/early_efficiency.csv'); out('efficiency', {f'{a}_{c}': dict(lo=r(v.lo), hi=r(v.hi), eff=r(v.eff), err=r(v.err)) for (a, c), v in q.groupby(['arm', 'cls'])})
q = pd.read_csv(H + 'syst/pulls.csv'); q = q[q.kind == 'independent']; print(len(q), q.pull.abs().gt(2).sum()); out('pulls', [dict(q=a, p=round(float(v), 2)) for a, v in zip(q.quantity, q.pull)])
out('gaps', pd.read_csv(R + '/pass2/gaps/results/final_gaps.csv').to_dict('records'))
