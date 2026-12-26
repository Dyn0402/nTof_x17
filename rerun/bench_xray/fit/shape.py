"""shape.py -- does the clipped charge of the 490 V data follow the unclipped charge of the low-voltage data? Same m scale, same cuts, so the shape of the spectrum above m = 0.65 must agree (up to the detection efficiency)."""
from compare import *
from scipy.stats import ks_2samp, mannwhitneyu
D = pd.read_parquet(f'{OUT}/points2_low_pool.parquet'); D['V'] = [int(x[2:]) if len(x) > 3 else 490 for x in D.row]; D['ch'] = D.row.str[0]; E = [.65, .85, 1.05, 1.25, 1.45, 1.75, 2.05, 3]
for l, s in (('no asym', 'good0'), ('asym', 'good')):
    g = D[D[s] & D.mb.between(.65, 3)]; S = {'high A': g[g.V == 490], 'low A': g[(g.V < 490) & (g.ch == 'A')], 'low B': g[g.ch == 'B'], 'low': g[g.V < 490], 'low unclipped': g[(g.V < 490) & ~g.sat]}
    print(l, 'bins', E); [print(f'  {k:14s} n {len(v):4d} median {v.mb.median():.3f}', (np.histogram(v.mb, E)[0] / len(v)).round(3).tolist()) for k, v in S.items()]
    for a, b in (('high A', 'low'), ('high A', 'low A'), ('low A', 'low B')): print('  KS', a, b, ks_2samp(S[a].mb, S[b].mb).pvalue.round(4), 'rank', mannwhitneyu(S[a].mb, S[b].mb).pvalue.round(4))
