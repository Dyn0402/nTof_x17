"""li8.py -- 8Li made in the B4C disc by earlier pulses: triggers at 8-20 ms per pulse against the 8Li index i8 = sum q exp(-dt/1.21 s) of the earlier pulses of the same run. -> li8.csv"""
from split import *; rows=[]
TAU=.8387/np.log(2)
def index(r):
    z=load_(r); b=z['pk_BunchNumber']; t=z['pk_psTime']/1e9; q=z['pk_PulseIntensity']/7e12; o=np.argsort(b); b,t,q=b[o],t[o],q[o]; ok=t>1e6
    b,t,q=b[ok],t[ok],q[ok]; D=t[:,None]-t[None,:]; W=np.where((D>.05)&(D<15),np.exp(-np.clip(D,0,50)/TAU),0)@q; return dict(zip(b,W)),dict(zip(b,q)),t
import lib; load_=lib.load
for c in('B4C','3Hew','prod'):
    E,t,s,b,d=D_=E2(c); I=[];qq=[];key=[]
    for r in CF[c]:
        if not os.path.exists(f'cache/ev_{r}.parquet'): continue
        m,q,tt=index(r); z=load_(r); P,dt,bl,qb=prep(r)
        for x,y in zip(bl,qb):
            if x in m: I.append(m[x]); qq.append(y); key.append((r,x))
        if r in(224451,224457,224548): print(r,'bunches',len(bl),'with time',sum(x in m for x in bl),'spacing',np.percentile(np.diff(np.sort(tt)),[5,25,50,75]).round(2))
    I,qq=np.array(I),np.array(qq); print(c,'mean index',(I*1).mean().round(3),'quantiles',np.percentile(I,[10,50,90]).round(2),'shares >.3',(I>.3).mean().round(2))
    K=pd.MultiIndex.from_tuples(key)
    for e in(3.3,5,6):
        for lo,hi in((6,9),(12,20)):
            k=(E>=e)&(t>=lo)&(t<hi)&(s>0); n=d[k].groupby(['run','bunch']).size().reindex(K,fill_value=0).to_numpy()
            # model n = q*(a) + const8*i8*(hi-lo)
            from scipy.optimize import minimize
            cs=(Ec_:=cos()[0]>=e).sum()/LV*(hi-lo); f=lambda p:-(n*np.log(np.maximum(p[0]*qq+p[1]*I+cs,1e-9))-(p[0]*qq+p[1]*I+cs)).sum()
            r_=minimize(f,[n.mean(),.01],method='Nelder-Mead',options=dict(xatol=1e-5,fatol=1e-4,maxiter=4000)); p=r_.x; M=np.stack([qq,I]); mu=p[0]*qq+p[1]*I+cs; Cv=np.linalg.inv((M/mu)@M.T); rows.append(dict(cfg=c,cut=e,win=f'{lo}-{hi}',per_pulse=p[0],k8=p[1],e8=Cv[1,1]**.5,k8_Hz=p[1]/(hi-lo)*1e3,e_Hz=Cv[1,1]**.5/(hi-lo)*1e3,rel=p[1]/p[0]))
R=pd.DataFrame(rows); R.to_csv('li8.csv',index=False); print(R.round(4).to_string())
