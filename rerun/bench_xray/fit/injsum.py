"""injsum.py -- tables of the injection test (inj_<row>_<source>.parquet) -> inj_summary.csv. Qb = Q for pairs; for a point hidden under the muon in one view, twice the charge of the clean view."""
from ptlib import *
import pandas as pd
def best(d): return np.where(d.kind == 'x', 2 * d.q_x, np.where(d.kind == 'y', 2 * d.q_y, d.Q))
if __name__ == '__main__':
    R = []
    for s in ('model', 'data'):
        f = f'{OUT}/inj_A1_{s}.parquet'
        if not os.path.exists(f): continue
        d = pd.read_parquet(f); d['Rb'] = best(d) / d.Q0; g = d[d.found]; pt = (g.asym if 'asym' in g else (g.q_x - g.q_y) / g.Q).abs() < .2; S = lambda x: (x.quantile(.84) - x.quantile(.16)) / 2
        print(s, 'eff by separation x charge\n', d.pivot_table(index=pd.cut(d.sep, [3, 6, 10, 15, 25, 40, 300]), columns='m', values='found', observed=True).round(2).to_string()); print(' eff by drift time\n', d.pivot_table(index=pd.cut(d.u0, [0, 100, 200, 400, 600, 790]), columns='m', values='found', observed=True).round(2).to_string())
        t = g.groupby(['kind', 'm']).agg(n=('R', 'size'), R=('R', 'median'), sR=('R', S), Rb=('Rb', 'median'), sRb=('Rb', S), lo=('Rb', lambda x: x.quantile(.05)), hi=('Rb', lambda x: x.quantile(.95)), clip=('sat', 'mean')); print(t.round(3).to_string()); R.append(t.assign(source=s))
        g = g.assign(fc=np.maximum(g.fclip_x, g.fclip_y)); print(g.groupby(pd.cut(g.fc, [-.01, 0, .2, .4, .6, .8, 1]), observed=True).agg(n=('Rb', 'size'), Rb=('Rb', 'median'), s=('Rb', S), lo=('Rb', lambda x: x.quantile(.05)), hi=('Rb', lambda x: x.quantile(.95))).round(3).to_string())
        h = g[g.kind == 'pair']; print(' position error x/y [mm], time error [ns] (pairs)', *[round(float(S(z)), 3) for z in (h.p_x - h.p0t_x, h.p_y - h.p0t_y, h.ta_x - h.ta0_x, h.ta_y - h.ta0_y)]); print(' free widths 90/95 %', h[['slf_x', 'slf_y', 'st2f_x', 'st2f_y']].quantile([.9, .95]).round(2).values.tolist())
    pd.concat(R).to_csv(f'{OUT}/inj_summary.csv')
