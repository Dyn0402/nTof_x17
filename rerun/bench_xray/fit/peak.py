"""peak.py <row ...> -- quick look at the argon peak of points_<row>: position and width in mb (charge over the local muon median), for the pair and the one-view candidates, against drift time and clipping.
Point cuts used here (chosen on Run 1): |asym| < 0.2 (also when one view is hidden under the muon: without it the one-view class is mostly electrons), extra variance < 0.5 / 0.6 mm2, longitudinal width < 40 / 60 ns, view times within 60 ns, -40 < u < 900 ns, < 90 strips, chi2n < 300, strips 8-503 in x and 32-474 in y (role `select`), r_mu > 6 mm."""
from ptlib import *
import pandas as pd
from scipy.optimize import minimize
def good(p, r=6):
    a = (p.st2f_x < .5) & (p.slf_x < 40) | (p.kind == 'y'); b = (p.st2f_y < .6) & (p.slf_y < 60) | (p.kind == 'x'); Y = 398.58 / 512
    return a & b & (p.nstr < 90) & p.u.between(-40, 900) & (p.u_x - p.u_y).abs().lt(60) & (p.asym.abs() < .2) & p.p_x.between(8 * Y, 503 * Y) & p.p_y.between(32 * Y, 474 * Y) & ~(p.r_mu < r) & ~p.dead_x & ~p.dead_y
def ml(e, lo=.28, hi=.72):
    e = e[(e > lo) & (e < hi)]; f = lambda v: 1e9 if not (.35 < v[0] < .65 and .015 < v[1] < .15 and 0 <= v[2] <= 1) else -np.log(v[2] * np.exp(-.5 * ((e - v[0]) / v[1]) ** 2) / v[1] / 2.5066 + (1 - v[2]) / (hi - lo)).sum()
    r = min((minimize(f, [m, .05, .7], method='Nelder-Mead') for m in (.44, .5, .55)), key=lambda r: r.fun).x; return r, len(e)
if __name__ == '__main__':
    P = pd.concat([pd.read_parquet(f'{OUT}/points_{r}.parquet') for r in sys.argv[1:]]); g = P[good(P)]; print(len(P), 'fitted', len(g), 'point-like', g.kind.value_counts().to_dict()); rng = np.random.default_rng(1); print('mb 0-2 in 0.05:', np.histogram(g.mb, np.arange(0, 2.01, .05))[0])
    for l, c in [('all', g.mb > 0), ('pair', g.kind == 'pair'), ('one view', g.kind != 'pair'), ('not clipped', ~g.sat), ('clipped', g.sat)] + [(f'u {a}-{b}', g.u.between(a, b)) for a, b in ((-40, 250), (250, 500), (500, 900))]:
        e = g.mb[c].to_numpy(); 
        if ((e > .28) & (e < .72)).sum() < 15: continue
        r, n = ml(e); B = np.array([ml(rng.choice(e, len(e)))[0] for _ in range(60)]).std(0); print(f'{l:12s} n(0.28-0.72) {n:4d}  mean {r[0]:.3f} +- {B[0]:.3f}  sigma {r[1]:.3f} +- {B[1]:.3f}  peak share {r[2]:.2f} +- {B[2]:.2f}')
