import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
O=pd.read_parquet('cal.parquet'); MED=0;O=O[O.t_ns>20e6]
def fit(x):
    x=x[abs(x-MED)<11]
    def nll(v):
        c,h,s,f1,fb=v; f1,fb=abs(f1),abs(fb)
        if f1+fb>1 or not .4<s<3: return 1e9
        return -np.log((1-f1-fb)*norm.pdf(x,c-h,s)+f1*norm.pdf(x,c+h,s)+fb/22).sum()
    return min((minimize(nll,(np.median(x)+a,2.2,1.1,.5,.05),method='Nelder-Mead',options=dict(maxiter=4000)) for a in(-1.5,0,1.5)),key=lambda r:r.fun).x
MED=O.dw.median(); print("median",MED); x=O.dw.to_numpy(); print('all',len(x),fit(x).round(2)); print(np.histogram(x,np.arange(0,30,1)))
b=(O.pmv_A>112)&(O.pmv_C>151); print('both plastics',b.sum(),fit(O.dw[b].to_numpy()).round(2)); print('only A',fit(O.dw[(O.pmv_C<60)].to_numpy()).round(2),(O.pmv_C<60).sum()); print('only C',fit(O.dw[(O.pmv_A<60)].to_numpy()).round(2),(O.pmv_A<60).sum())
print('both, both ends read',fit(O.dw[b&O.wboth_A&O.wboth_C].to_numpy()).round(2))
for r,q in O[b].groupby(pd.cut(O.run[b],[83,95,105,115,125,135,145,170])): print(r,len(q),fit(q.dw.to_numpy()).round(2))
