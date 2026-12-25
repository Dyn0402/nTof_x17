"""repeat.py -- do tracks repeat at the same place in later triggers of the same bunch?  Same-place (< 4 mm in both views) pairs within a bunch against pairs of one bunch with the next bunch (same time slices)."""
import numpy as np,pandas as pd
rows=[]
for a in 'ABCD':
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=['run','tag','ev','bunch','ms','x_local','y_local','q_total'],filters=[('gated','==',True),('ms','>=',3),('cosmic','==',False),('run','>=',84)]).sort_values(['tag','ev']); 
    b=(d.tag!=d.tag.shift())|(d.bunch!=d.bunch.shift()); d['b']=b.cumsum()
    for lo,hi in ((3,8),(8,15),(15,25),(25,76)):
        g=d[(d.ms>=lo)&(d.ms<hi)]; bi=g.b.to_numpy(); x,y,t,q,ev=[g[c].to_numpy() for c in ('x_local','y_local','ms','q_total','ev')]
        S=[];N=[]
        for k in range(1,25):
            same=(bi[k:]==bi[:-k])&(ev[k:]!=ev[:-k]); nxt=(bi[k:]==bi[:-k]+1); near=(abs(x[k:]-x[:-k])<4)&(abs(y[k:]-y[:-k])<4); dt=t[k:]-t[:-k]
            S.append(np.c_[dt[same],near[same]]); N.append(near[nxt])
        S=np.concatenate(S); N=np.concatenate(N); p0=N.mean() if len(N) else np.nan; 
        for u,v in ((0,.3),(.3,.6),(.6,1.2),(1.2,3),(3,10),(10,50)):
            m=(S[:,0]>=u)&(S[:,0]<v); n=m.sum()
            if n<200: continue
            p=S[m,1].mean(); rows.append(dict(arm=a,slice=f'{lo}-{hi}',dt=f'{u}-{v}',pairs=n,same=p*100,null=p0*100,excess=(p-p0)*100,err=np.sqrt(max(p,1/n)*(1-p)/n+p0/max(len(N),1))*100))
R=pd.DataFrame(rows); R['z']=R.excess/R.err; R.to_csv('repeat.csv',index=False); print(R.round(3).to_string())
