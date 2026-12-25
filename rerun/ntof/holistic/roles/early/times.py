"""times.py -- plastic singles per nominal pulse against time: H = height of the 2.2 MeV hydrogen Compton step (dN/dE at 1.4-1.8 minus 2.4-2.8 MeV), hard = 3.2-7 MeV, for each target at matched gain; ratios to 3He of the same wiring -> times.csv"""
from spec import *; import pandas as pd
def gains(X,ref,K,MV):
    out={}
    P,H,Q,TE,AE=ref; i,j=np.searchsorted(TE,[3.9,12]); 
    for c,(P1,H1,Q1,_,_) in X.items():
        for k in K:
            m=MV[k]; h0=np.r_[0,np.cumsum(H[k][:,i:j].sum((0,1)))]/Q.sum(); h1=np.r_[0,np.cumsum(H1[k][:,i:j].sum((0,1)))]; e=np.array([1.2,1.4,1.6,1.8,2.,2.2,2.4,2.7]); f=lambda h,mm:np.diff(np.interp(np.log(e*mm),np.log(AE),h)); r0=f(h0,m); best=(1e99,)
            for g in np.geomspace(.2,1.4,240):
                r1=f(h1,m*g); s2=r1+1+(.02*r1)**2; N=(r1*r0/s2).sum()/(r0*r0/s2).sum(); c2=((r1-N*r0)**2/s2).sum()+(1e6 if N<=0 or e[-1]*m*g<12 else 0)
                # maximise edge match
                if c2<best[0]: best=(c2,g,N/Q1.sum())
            out[c,k]=best
    return out
def run(refc='3He prod'):
    X={c:load(r) for c,r in G.items() if any(os.path.exists(f'{D}d/e_{x}.npz') for x in r)}; K=list(MV); g=gains(X,X[refc],K,MV); rows=[]
    for c,(P,H,Q,TE,AE) in X.items():
        for k in K:
            m=MV[k]*g[c,k][1]
            for i in range(0,60,3):
                h=H[k][:,i:i+3].sum((0,1)); C=lambda a,b:cum(h,AE/m,b)-cum(h,AE/m,a)
                a,b,hd,lo=C(1.4,1.8),C(2.4,2.8),C(3.2,7),C(.15,.31); rows.append(dict(cfg=c,bar=k,gain=g[c,k][1],chi2=g[c,k][0],t0=TE[i],t1=TE[i+3],Q=Q.sum(),H=(a-b)/.4/Q.sum(),eH=(a+b)**.5/.4/Q.sum(),hard=hd/Q.sum(),ehard=max(hd,1)**.5/Q.sum(),low=lo/Q.sum(),elow=max(lo,1)**.5/Q.sum(),above=(cum(h,AE/m,20)-cum(h,AE/m,8))/Q.sum()))
    T=pd.DataFrame(rows); T.to_csv(D+'times.csv',index=False); return T
if __name__=='__main__':
    T=run(); pd.set_option('display.width',250); print(T.groupby(['cfg','bar']).gain.first().unstack().round(3)); print(T.groupby(['cfg','bar']).chi2.first().unstack().round(0))
    for v in('H','hard','low'):
        S=T.groupby(['cfg','t0'])[v].sum().unstack(0); print(v,'sum of 8 bars per pulse'); print(S.round(1).to_string()); print((S.div(S['3He'],axis=0)).round(3).to_string())
