"""zero.py -- windows without protons inside beam runs: Poisson regression of the triggers per window on indices of earlier pulses. Cosmics from beam-off runs, or free, or per run group."""
import numpy as np,pandas as pd; from scipy.optimize import minimize
from base import W,zo,off,TOFF,O,NB,I8
Zv=pd.read_parquet(O+'zero.parquet'); w=W[W.beam&(W.q<.05)&(W.ps>1e6)].copy(); y=Zv[Zv.beam&(Zv.t<80)]
b=W[W.beam&(W.q>.1)]; M={k:b[k].mean() for k in('i8','i16','i28')}; own=b.q.mean(); MI=np.array([1,M['i8']+own*np.exp(-.045/1.21),M['i16']+own,M['i28']+own])
def cnt(e,arms=range(4)): 
    s=y[(y.E>=e[0])&(y.E<e[1])&(y.i//2).isin(list(arms))].groupby(['run','b']).size(); return s.reindex(pd.MultiIndex.from_arrays([w.run,w.b]),fill_value=0).to_numpy()
def cosm(e,arms=range(4)): c=zo[(zo.E>=e[0])&(zo.E<e[1])&(zo.i//2).isin(list(arms))]; return len(c)/TOFF,len(c)**.5/TOFF
allc=cnt((0,1e9)); ok=(allc<=12)&np.isfinite(w.i8.to_numpy())
def reg(e,X=('i8',),arms=range(4),prior=True,sel=None,tau=None):
    k=ok if sel is None else ok&sel; c0,ec=cosm(e,arms); n=cnt(e,arms)[k]; A=np.c_[np.ones(k.sum()),w.loc[k,list(X)].to_numpy()]*.08; p=np.r_[c0,np.zeros(len(X))]
    for _ in range(50): m=np.maximum(A@p,1e-3); F=(A/m[:,None]).T@A; g=A.T@((n-m)/m); 
    p=np.r_[max(n.mean()/.08*.8,.05),np.full(len(X),.5)]
    for _ in range(200):
        m=np.maximum(A@p,1e-3); F=(A/m[:,None]).T@A; g=A.T@((n-m)/m)
        if prior: F[0,0]+=1/ec**2; g[0]-=(p[0]-c0)/ec**2
        d=np.linalg.solve(F,g); p=p+.7*d
        if abs(d).max()<1e-8: break
    C=np.linalg.inv(F); m=np.maximum(A@p,1e-3); return p,np.sqrt(np.diag(C)),2*(m-n+np.where(n>0,n*np.log(np.maximum(n,1)/m),0)).sum(),len(n)-len(p),C,(c0,ec)
if __name__=='__main__':
    print('windows',ok.sum(),'mean i8 %.3f i16 %.2f'%(w.i8[ok].mean(),w.i16[ok].mean()),'beam windows',{k:round(v,3) for k,v in M.items()},'own',round(own,3)); print('i8 distribution',np.histogram(w.i8[ok],[0,.02,.1,.2,.35,.45,.6,1,2])[0])
    for e in((2.5,3.3),(3.3,4.5),(4.5,7.5),(3.3,7.5),(7.5,13),(13,99)):
        for X in(('i8',),('i8','i16'),('i16',)):
            for pr in(True,False):
                p,s,dv,nd,C,c0=reg(e,X,prior=pr); print(e,'+'.join(X),'cos prior' if pr else 'cos free ','cos %.2f+-%.2f (off %.2f+-%.2f)'%(p[0],s[0],*c0),' '.join(f'{x} {a:.2f}+-{b:.2f}' for x,a,b in zip(X,p[1:],s[1:])),f'dev {dv:.1f}/{nd}')
    for a in range(4): p,s,dv,nd,C,c0=reg((3.3,7.5),arms=(a,)); q,r,*_=reg((3.3,7.5),arms=(a,),prior=False); print('arm','ABCD'[a],f'A8 {p[1]:.2f}+-{s[1]:.2f}  cos free: cos {q[0]:.2f}+-{r[0]:.2f} vs off {c0[0]:.2f}  A8 {q[1]:.2f}+-{r[1]:.2f}')
    n=cnt((3.3,7.5)); 
    for lo,hi in((0,.02),(.02,.1),(.1,.3),(.3,.45),(.45,.6),(.6,3)): k=ok&(w.i8>=lo).to_numpy()&(w.i8<hi).to_numpy(); print(f'i8 {lo}-{hi}: windows {k.sum()} mean i8 {w.i8[k].mean():.3f} i16 {w.i16[k].mean():.2f} rate {n[k].sum()/k.sum()/.08:.2f}+-{n[k].sum()**.5/k.sum()/.08:.2f} Hz')
