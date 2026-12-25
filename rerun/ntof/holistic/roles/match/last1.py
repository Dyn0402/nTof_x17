"""last1.py -- closing checks: bookkeeping sum, random-pair time dependence, purity of the pair time cut, remaining unmatched, null times -> purity.csv, bookkeeping.csv"""
from common import *; import pandas as pd,numpy as np
from scipy.optimize import curve_fit
pd.set_option('display.width',220)
b=pd.read_csv('book2.csv'); print('BOOK2 cols',b.columns.tolist()); print(b.select_dtypes('number').sum().to_string())
b1=pd.read_csv('book1.csv'); print('BOOK1'); print(b1.select_dtypes('number').sum().to_string())
R=pd.read_csv('pairs3.csv'); R=R[R.t_hi-R.t_lo<30]
for a in 'AC':
    q=R[R.arm==a]; e=lambda t0,t1:29.14*(np.exp(-t0/29.14)-np.exp(-t1/29.14))/(t1-t0)
    for col in('random','prompt'):
        y,s=q[col+'_pct'].values,q[f'e_{col}_pct'].values; w=1/s**2; m=(w*y).sum()/w.sum(); print(a,col,'constant',m,'chi2',(w*(y-m)**2).sum(),'/4')
    x=e(q.t_lo.values,q.t_hi.values); A=np.c_[x,np.ones(5)]; W=np.diag(1/q.e_random_pct**2); C=np.linalg.inv(A.T@W@A); p=C@A.T@W@q.random_pct.values; r=(q.random_pct-A@p)/q.e_random_pct; print(a,'random = a exp(-t/29.14)+c',p,np.sqrt(np.diag(C)),'chi2',(r**2).sum(),'/3')
from pairs3 import pairs
P=pd.read_parquet('pairs_t.parquet'); out=[]
for a in 'AC':
    q=P[(P.arm==a)&(P.t_since_flash_ns>25e6)].sort_values('track_id'); g=q.groupby(['run','subrun','tag','event_id'],observed=True).tc.agg(['size','first','last']); g=g[g['size']==2]; dtc=(g['first']-g['last']).abs()
    p=pairs(q); p['dtc']=dtc.reindex(p.index); z=np.load(f'pairs3_{a}.npz'); rb=z['random'].sum()/600; far=p.dt.between(300,600); near=p.dt<120
    pf=z['prompt'][8:].sum()/max(z['o'][8:].sum(),1)
    for n,cn,cf in[('tc<%d'%c,(p.dtc[near]<c).mean(),(p.dtc[far]<c).mean()) for c in(150,300)]: out.append(dict(arm=a,cut=n,kept_prompt_like=cn,kept_far=cf))
    pr=z['prompt'];cp=np.cumsum(pr)
    for k in(80,120,160,240,320): i=k//40; out.append(dict(arm=a,cut=f'tb<{k}',kept_prompt_like=cp[i-1]/cp[-1],kept_far=k/600,purity=cp[i-1]/(cp[i-1]+rb*k)))
    print(a,'prompt share of the pairs with dtb>320:',pf)
O=pd.DataFrame(out).round(3); O.to_csv('purity.csv',index=False); print(O.to_string())
u=pd.read_parquet('unm2.parquet'); print('unm2',len(u),u.columns.tolist()); print(u.head(3).T)
