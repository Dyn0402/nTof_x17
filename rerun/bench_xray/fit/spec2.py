"""spec2.py <row ...> -- spectra of points2 with and without the asymmetry cut, unclipped share against m, argon peak"""
from compare import *
from peak import ml
b = np.r_[np.arange(.05, 2.01, .1), 2.4, 3, 5]
if __name__ == '__main__':
    d = pd.concat([pd.read_parquet(f'{OUT}/points2_{r}.parquet') for r in sys.argv[1:]]); d = d[~(d.r_mu < 12)]; rng = np.random.default_rng(3); print('bins', b.round(2).tolist())
    for l, c in (('no asym cut', d.good0), ('asym < 0.2 ', d.good), ('unclipped  ', d.good & ~d.sat)): print(l, c.sum(), np.histogram(d.mb[c], b)[0].tolist())
    t = d[d.good].groupby(pd.cut(d.mb[d.good], [.05, .25, .35, .6, .8, 1, 1.2, 1.5, 2, 5]), observed=True).sat.agg(['size', lambda x: 1 - x.mean()]); print('unclipped share', t.round(2).to_records().tolist())
    e = d.mb[d.good].to_numpy()
    if ((e > .3) & (e < .7)).sum() > 14:
        for lo, hi in ((.28, .72), (.33, .56)): r, n = ml(e, lo, hi); B = np.array([ml(rng.choice(e, len(e)), lo, hi)[0] for _ in range(60)]).std(0); print(f'argon, window {lo}-{hi}: n {n} mean {r[0]:.3f} +- {B[0]:.3f} sigma {r[1]:.3f} +- {B[1]:.3f} share {r[2]:.2f}'); 
        w = e[(e > .33) & (e < .58)]; print('median of 0.33-0.58: %.3f +- %.3f (%d)' % (np.median(w), 1.25 * w.std() / len(w) ** .5, len(w)))
