"""tailsys.py -- how the shape of the capture tail moves tau (sample L): fits of several shapes that all describe the data -> tailsys.csv"""
import fit,main12b as m; from main12b import *
rows=[]; A=lambda l,o:rows.append(dict(tail=l,tau=bl(o['tau']),err=o['err'],chi2=o['chi2'],ndf=o['ndf'],n=o['p'][4]*5))
for t0 in(18.,20.,22.,25.):
    A(f'power, n free, {t0:.0f}',L_(t0)); A(f'power, n=4, {t0:.0f}',L_(t0,n=4.))
    fit.MAXW=True; A(f'Maxwell 300 K, n free, {t0:.0f}',L_(t0)); A(f'Maxwell 300 K, n=4, {t0:.0f}',L_(t0,n=4.)); fit.MAXW=False
# tail shape from data: early 8-13 ms captures extrapolated by the same formula in a common fit from 12 ms
for t0 in(12.,14.,16.):
    A(f'power, n free, {t0:.0f}',L_(t0)); fit.MAXW=True; A(f'Maxwell, n free, {t0:.0f}',L_(t0)); fit.MAXW=False
R=pd.DataFrame(rows); R.to_csv('tailsys.csv',index=False); print(R.round(3).to_string())
