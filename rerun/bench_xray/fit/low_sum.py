"""low_sum.py -- low-voltage sub-runs: muon finding against voltage, median muon charge, pooled spectrum in m, unclipped share, argon position against voltage. Reads points2_* (made here for finished rows).
Muon finding is judged by muons per event and by the shape of Qn / M (10 % quantile and share below 0.6 M): lost small muons would raise both the quantile and M."""
from points2 import *
from spec2 import b as BB
from peak import ml
import uproot, low
REF = {'A': ['A1', 'A2'], 'B': ['B']}
def nev(r):
    c = fb.config(r); from wft.io import subrun_files; return sum(uproot.open(p)['nt'].num_entries for p in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, c.MX17_FEU_X))
import find_blobs as fb; low.patch(fb)
rng = np.random.default_rng(5); P = []; T = []
def pk(e, lo=.33, hi=.56):
    e = np.asarray(e); n = ((e > lo) & (e < hi)).sum()
    if n < 12: return n, np.nan, np.nan, np.nan
    r = ml(e, lo, hi)[0]; B = np.array([ml(rng.choice(e, len(e)), lo, hi)[0] for _ in range(60)]).std(0); return n, r[0], B[0], r[1]
for r in REF['A'] + low.ROWS[:7] + REF['B'] + low.ROWS[7:]:
    if not os.path.exists(f'{OUT}/refit_{r}_drop+T.parquet') and r != 'B': continue
    m = mu(r); q = m[(m.chi2_x < 200) & (m.chi2_y < 200) & (m.asym.abs() < .3)].Qn; M = q.median(); N = nev(r); o = dict(row=r, ev=N, mu=len(q), mu_ev=len(q) / N, M=M, eM=1.25 * q.std() / len(q) ** .5, q10=(q / M).quantile(.1), lt6=(q < .6 * M).mean(), clip=(m.clip_x | m.clip_y).mean())
    if r != 'B': use(r); d = make([r]); d = d[~(d.r_mu < 12)]; P.append(d); o |= dict(pairs=len(d), good=d.good.sum(), g1e4=1e4 * d.good.sum() / N)
    T.append(o)
print(pd.DataFrame(T).round(3).to_string()); D = pd.concat(P); D.to_parquet(f'{OUT}/points2_low_pool.parquet'); D['V'] = [int(x[2:]) if len(x) > 3 else 490 for x in D.row]; D['ch'] = D.row.str[0]
for l, c in (('A low', (D.ch == 'A') & (D.V < 490)), ('B low', D.ch == 'B'), ('A+B low', D.V < 490), ('A1+A2', D.V == 490)):
    d = D[c]; print(f'\n== {l}'); [print(k, s.sum(), np.histogram(d.mb[s], BB)[0].tolist()) for k, s in (('no asym cut', d.good0), ('asym<.2', d.good), ('unclipped', d.good & ~d.sat))]
    g = d[d.good]; t = g.groupby(pd.cut(g.mb, [.05, .35, .6, .8, 1, 1.2, 1.5, 2, 5]), observed=True).sat.agg(['size', lambda x: (~x).sum()]); print('n, unclipped', {str(i): v for i, v in zip(t.index, t.values.tolist())})
    print('argon .33-.56 n mean err sigma', np.round(pk(g.mb), 3), ' unclipped only', np.round(pk(g.mb[~g.sat]), 3), ' median .33-.58 %.3f' % g.mb[g.mb.between(.33, .58)].median())
L = D[(D.V < 490) & D.good]; L = L[L.mb.between(.33, .58)]
for l, c in (('A 455-465', (L.ch == 'A') & (L.V <= 465)), ('A 470-485', (L.ch == 'A') & (L.V >= 470)), ('B 450-465', (L.ch == 'B') & (L.V <= 465)), ('B 470-485', (L.ch == 'B') & (L.V >= 470)), ('<=465', L.V <= 465), ('>=470', L.V >= 470)): e = L.mb[c]; print(l, 'n', len(e), 'median %.3f +- %.3f' % (e.median(), 1.25 * e.std() / max(len(e), 1) ** .5))
g = D[D.good0 & (D.V < 490) & (D.mb > .65)]; print('\nlow V, m > .65: x/y unclipped', np.exp(np.log(g.bx / g.by)[~g.sat]).median().round(3), (~g.sat).sum(), 'clipped', np.exp(np.log(g.bx / g.by)[g.sat]).median().round(3), g.sat.sum())
