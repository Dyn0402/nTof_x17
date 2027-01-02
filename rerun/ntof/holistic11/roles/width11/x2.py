"""x2.py -- is V the same in every column of x_local? Constant and beam variants against the calibrated column values; total without the two widest columns; muons in the same columns. -> x2.csv"""
import numpy as np,pandas as pd; from scipy.stats import chi2 as X2; from lib11 import det,mucls,r68,gcore
R=pd.read_csv('a4_cells.csv'); R=R[R.by=='x'].copy(); R['V']=(R.new+R.old)/2; R['e']=np.hypot(R[['e_new','e_old']].max(axis=1),(R.new-R.old)/2); R['c']=1.; P=det()['mu']; O=[]
for a,g in [*R.groupby('arm'),('all',R)]:
    for c in('c','d_wide10','d_half','S'):
        T=n=0; am=[]
        for b,h in g.groupby('arm'):
            wi=1/h.e**2; k=(wi*h[c]*h.V).sum()/(wi*h[c]**2).sum(); T+=(wi*(h.V-k*h[c])**2).sum(); n+=len(h)-1; am.append(round(k,2))
        O.append((a,c,T,n,X2.sf(T,n),am))
O=pd.DataFrame(O,columns='arm cause chi2 ndf p amp'.split()); O.to_csv('x2.csv',index=False); print(O.to_string())
for a in 'AC':
    m=mucls(P,a)
    for r in R[R.arm==a].itertuples(): k=m.x.between(r.lo2,r.hi2); print(a,r.lo2,r.hi2,'V %.0f +- %.0f'%(r.V,r.e),'muons r68 %.1f core %.1f mrad n %d'%(r68(m.r[k]),gcore(m.r[k]),k.sum()))
