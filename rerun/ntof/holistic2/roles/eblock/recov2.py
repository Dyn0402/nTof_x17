"""recov2.py -- recovery time at half pick-up (F = 0.5: the signal of a channel follows its pick-up, partial.py), with the pulse factors g of recov.py; also F = 0.25 and 0.7 as limits.
P(works at t) = A_c L(ln(t/(T_c g_b))/S_c); A_c = share of late triggers above the limit (fluctuation of the noise in one trigger).  -> recov2_ch.parquet"""
import numpy as np,pandas as pd,sys
from statelib import *
from recov import G
SS=np.geomspace(.02,.5,12)
def one(a):
    k,f,gp=a; s=load(f'state/{k}_{f}.npz'); o=[]
    for c in ('ded','par'):
        q=gp[(gp.key==k)&(gp.feu==f)&(gp.cls==c)]
        if not len(q): continue
        g=pd.Series(q.lng.to_numpy(),q.bunch); m=np.flatnonzero(s['ok']&(s['ms']>1.5)&(s['ms']<40)&((s['I']>=600)==(c=='ded'))&np.isin(s['bunch'],g.index)); lt=(np.log(s['ms'][m])-g.reindex(s['bunch'][m]).to_numpy()).astype(np.float32); la=s['ok']&(s['ms']>32)
        for F in (.25,.5,.7):
            lim=np.maximum(F*s['a'][:,None]*s['med'],FL); Y=(s['w']>=lim); A=np.clip(Y[la].mean(0),.3,.995); Y=Y[m].astype(np.float32); best=np.full(512,-np.inf); T=np.zeros(512); S=np.zeros(512); E=np.zeros(512)
            for si in SS:
                L=1/(1+np.exp(-np.clip((lt[:,None]-G[None])/si,-30,30))); 
                # A differs per channel: use 8 groups of A
                for Ai in np.unique(np.round(A,2)):
                    j=np.flatnonzero(np.round(A,2)==Ai); P=np.clip(.003+(Ai-.003)*L,1e-4,1-1e-4); LL=np.log(P).astype(np.float32).T@Y[:,j]+np.log(1-P).astype(np.float32).T@(1-Y[:,j]); i=LL.argmax(0); v=LL[i,np.arange(len(j))]; up=v>best[j]; jj=j[up]; best[jj]=v[up]; T[jj]=G[i[up]]; S[jj]=si
            o.append(pd.DataFrame(dict(key=k,feu=f,cls=c,F=F,ch=np.arange(512),lnT=T,S=S,A=A,live=~s['dead'])))
    return pd.concat(o)
if __name__=='__main__':
    from multiprocessing import Pool
    gp=pd.read_parquet('recov_pulse.parquet'); K=[k for k in keys() if 'run_161' not in k and 'run_76' not in k]; todo=[(k,f,gp[(gp.key==k)&(gp.feu==f)]) for k in K for f in (3,4,7,8,1,2)]; R=[]
    with Pool(2) as p:
        for i,r in enumerate(p.imap_unordered(one,todo)): R.append(r); print(i,r.key[0:1].item(),r.feu.iloc[0],{(c,F):round(float(np.exp(q.lnT[q.live].median())),2) for (c,F),q in r.groupby(['cls','F'])},flush=True)
    pd.concat(R).to_parquet('recov2_ch.parquet')
