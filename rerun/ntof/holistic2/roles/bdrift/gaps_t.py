"""gaps_t.py -- beam pauses inside DREAM sub-runs: B track fraction and velocity before and after; also the fraction after an equal time WITH beam."""
import numpy as np,pandas as pd
S=pd.read_csv('sparks.csv'); S=S[(S.run>=84)]; big=S[S.dip>3].t.to_numpy(); alls=S.t.to_numpy()
r=pd.read_parquet('cache/burst.parquet'); r=r[r.run>=84].sort_values('t'); X=pd.read_parquet('cache/bunch.parquet'); X=X[X.pi>1e12].sort_values('t'); xt=X.t.to_numpy()
E=pd.read_parquet('cache/ev.parquet',columns=['t','ms','coinc_B','has']); E=E[E.coinc_B&(E.ms>=15)]; et=E.t.to_numpy(); cs=np.r_[0,np.cumsum(E.has)]
d=pd.read_parquet('cache/v0.parquet',columns=['t','x_local','x_w']); d=d[d.x_local.abs()<130].sort_values('t'); dt=d.t.to_numpy(); u=(d.x_local-13).to_numpy(); w=d.x_w.to_numpy()*1000
def fr(a,b): i,j=np.searchsorted(et,[a,b]); return (cs[j]-cs[i]),(j-i)
def vel(a,b):
    i,j=np.searchsorted(dt,[a,b]); U,W=u[i:j],w[i:j]
    if len(U)<4: return np.nan
    v=np.linspace(2,45,87); r=(W[None]-v[:,None]*U[None]/239.1); return v[np.argmin(np.minimum(abs(r),3).sum(1))]
g=np.diff(xt); k=np.where(g>90)[0]; o=[]
for i in k:
    a,b=xt[i],xt[i+1]
    n0=fr(a-45,a+1); n1=fr(b-1,b+45)
    if n0[1]<15 or n1[1]<15 or b-a>7200: continue
    p=a-big[np.searchsorted(big,a)-1] if big[0]<a else np.nan
    o.append(dict(t=a,gap=b-a,n0=n0[0],N0=n0[1],n1=n1[0],N1=n1[1],v0=vel(a-60,a+1),v1=vel(b-1,b+45),dip_in=((big>a)&(big<b)).sum(),small=((alls>a)&(alls<b)).sum(),since=p))
o=pd.DataFrame(o); o['f0']=o.n0/o.N0; o['f1']=o.n1/o.N1; o.to_csv('gaps_t.csv',index=False); print(len(o),(o.dip_in>0).sum())
q=o[o.dip_in==0]; print(q[q.f0>.22].sort_values('gap').round(2).to_string())
for lo,hi in ((90,150),(150,300),(300,900),(900,7200)):
    z=q[(q.gap>lo)&(q.gap<=hi)]; h=z[z.f0>.22]; l=z[z.f0<.1]; print(lo,hi,'charged before: n',len(h),'f0',round(h.n0.sum()/h.N0.sum(),3),'f1',round(h.n1.sum()/h.N1.sum(),3),'v',h.v0.median(),h.v1.median(),'| discharged before n',len(l),'f0',round(l.n0.sum()/max(l.N0.sum(),1),3),'f1',round(l.n1.sum()/max(l.N1.sum(),1),3))
# expectation with beam: same start condition, same delay but beam on
