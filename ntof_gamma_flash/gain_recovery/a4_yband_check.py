"""a4_yband_check.py -- is the large early deficit in the y > +70 mm band of chamber A (a2_systematics.py) robust to the
truncation cut, and what do the two pulse types look like there?  Prints R(t) for cuts x > 0.7 / 1.0 / 1.4 in each y band,
plus the numbers of tracks above the cut and the fraction of low-charge (x < 0.4) tracks.  Writes results/yband_check.csv.
    ../../.venv/bin/python a4_yband_check.py
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import common as C, sagfit as S
d = pd.read_parquet(f'{C.SAG}/pop_norm.parquet', columns=['arm', 'sidx', 'pt', 'tb', 'lxy', 'yb'])
rows = []
for arm in 'AC':
    for b in range(3):
        s = d[(d.arm == arm) & (d.yb == b)]
        cube = S.hist_cube(s, 'lxy')
        c0 = cube.sum(0)
        for cut in (0.7, 1.0, 1.4):
            lg, err, boots, nab = S.gains_with_boot(cube, nboot=40, lxcut=np.log10(cut))
            R = 10 ** (lg[:, 1] - lg[:, 0]); Re = np.nanstd(10 ** (boots[:, :, 1] - boots[:, :, 0]), axis=0)
            for t in range(15):
                lowfrac = [c0[t, p, :np.searchsorted(C.LX_EDGES, np.log10(0.4))].sum() / max(c0[t, p].sum(), 1) for p in (0, 1)]
                rows.append(dict(arm=arm, yband=b, cut=cut, t_mid=C.T_MID[t], R=R[t], R_err=Re[t], n_par_above=int(nab[t, 0]), n_ded_above=int(nab[t, 1]),
                                 low_frac_par=lowfrac[0], low_frac_ded=lowfrac[1]))
r = pd.DataFrame(rows); r.to_csv(f'{C.RES}/yband_check.csv', index=False)
pd.set_option('display.width', 250)
q = r[(r.t_mid > 6) & (r.t_mid < 25)]
print(q.pivot_table(index=['arm', 'yband', 'cut'], columns='t_mid', values='R').round(3).to_string())
print(q[q.cut == 0.7].pivot_table(index=['arm', 'yband'], columns='t_mid', values='low_frac_ded').round(2).to_string())
print(q[q.cut == 0.7].pivot_table(index=['arm', 'yband'], columns='t_mid', values='low_frac_par').round(2).to_string())
