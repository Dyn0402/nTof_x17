"""steps.py -- when does the late step happen? One step at a free date in the run-by-run rates of role syst (stab_run.csv), scatter 1.2 % added"""
import pandas as pd,numpy as np
d=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/syst/stab_run.csv');d=d[(d.split=='all')&d.q.str.contains('triggers per 7e12')];d['T']=pd.to_datetime(d.t0,unit='s')
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True);out=[]
for a,(q,g) in zip(ax,d[d.arm=='sum'].groupby('q')):
    g=g.sort_values('t0');r=g[g.run>=84];m=np.average(r.y,weights=1/r.e**2);a.errorbar(g['T'],100*(g.y/m-1),100*g.e/m,fmt='o',ms=4);a.set(title=q,ylabel='% of mean');a.axhline(0,color='k',lw=.5)
    for D in('2026-07-28','2026-08-04','2026-08-07'):a.axvline(pd.Timestamp(D),color='C3',lw=.7)
    for excl in((),(162,)):
        s=r[~r.run.isin(excl)];w=1/(s.e**2+(.012*m)**2);y=s.y.values;w=w.values;c0=(w*(y-np.average(y,weights=w))**2).sum();res=[]
        for i in range(2,len(s)-1):
            A,B=np.average(y[:i],weights=w[:i]),np.average(y[i:],weights=w[i:]);res.append((c0-(w[:i]*(y[:i]-A)**2).sum()-(w[i:]*(y[i:]-B)**2).sum(),str(s['T'].iloc[i])[:13],int(s.run.iloc[i]),round(100*(B/A-1),2)))
        print(q,'without',excl,'chi2 const %.1f/%d'%(c0,len(s)-1),'best',sorted(res,reverse=True)[:4]);aug4=[r_ for r_ in res if r_[1]>='2026-08-04'][:1];aug7=[r_ for r_ in res if r_[1]>='2026-08-07'][:1];print('    4 Aug',aug4,' 7 Aug',aug7)
plt.savefig('fig_steps.png',dpi=120,bbox_inches='tight')
