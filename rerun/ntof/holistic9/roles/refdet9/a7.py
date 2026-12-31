"""a7: per time bin of the page figure: own |dt| fit with the unrelated tracks falling (joined through) and flat from -200; normalised to the role's late value -> parts9.csv"""
import pandas as pd,numpy as np
from scipy.optimize import minimize
P=pd.read_csv('../close2/parts.csv'); D=pd.read_parquet('cl/early_tracks.parquet'); D=D[D.ms>=8]; D['pl']=D.point_like.fillna(False).astype(bool); Bd=np.r_[np.arange(0,601,60),780]; B=np.arange(-240,661,60); rng=np.random.default_rng(1); O=[]
for a in 'AC':
    g=D[(D.arm==a)&D.own]; ev=g.drop_duplicates(['tag','event_id']).ms.to_numpy(); g=g[~g.pl]; n=g.groupby(['tag','event_id']).ms.transform('size'); p=g[n==2].sort_values(['tag','event_id']); t=p.t_arr_ns.to_numpy().reshape(-1,2); ms=p.ms.to_numpy()[::2]; dt=abs(t[:,0]-t[:,1]); one=g[(n==1)&(g.ms<14)].t_arr_ns.to_numpy(); s=D[(D.arm==a)&~D.own&~D.pl]; E=np.histogram(s.t_arr_ns[s.ms<14],B)[0].astype(float)
    f1=E.copy(); f1[2:8]=np.interp(np.arange(2,8),[1,8],[E[1],E[8]]); f2=np.ones(len(E))*E[8:12].mean(); f2[0]=E[0]; f2[12:]=E[12:]; late=np.histogram(dt[ms>40],Bd)[0].astype(float); Z={}
    for nm,f in (('fall',f1),('flat',f2)):
        c=rng.choice(len(f),400000,p=f/f.sum()); m=np.histogram(abs(rng.choice(one,400000)-B[c]-60*rng.random(400000)),Bd)[0]; m=m/m.sum(); lat=np.clip(late-m*late[5:].sum()/m[5:].sum()*.9,0,None); real=lat/lat.sum(); lr=100*lat.sum()/(ev>40).sum(); nz=P[(P.arm==a)&(P.lo>=40)].real.mean()/lr; Z[nm]=[]
        for lo,hi in P[P.arm==a][['lo','hi']].to_numpy():
            k=(ms>=lo)&(ms<hi); y=np.histogram(dt[k],Bd)[0]; N=((ev>=lo)&(ev<hi)).sum(); r=minimize(lambda q:(lambda mu:(mu-y*np.log(np.maximum(mu,1e-9))).sum())(abs(q[0])*real+abs(q[1])*m),[y.sum()*.6,y.sum()*.4],method='Nelder-Mead',options=dict(maxiter=4000,xatol=.01,fatol=1e-4)); A,U=abs(r.x); mu=np.maximum(A*real+U*m,1e-6); J=np.c_[real,m]; V=np.linalg.inv((J/mu[:,None]).T@J); Z[nm].append((100*A/N*nz,100*V[0,0]**.5/N*nz,100*y.sum()/N))
    q=P[P.arm==a].reset_index(drop=True); F,L=np.array(Z['fall']),np.array(Z['flat']); q['real_old'],q['unrel_old']=q.real,q.unrel; e=q.lo<25; st=F[:,1]; sy=abs(F[:,0]-L[:,0])/1
    q['fit_fall']=F[:,0]; q['fit_flat']=L[:,0]; q['tot']=F[:,2]; q['stat']=st; q.loc[e,'real']=F[e,0]; q.loc[e,'e_real']=np.hypot(st,sy)[e]; q.loc[e,'unrel']=(F[:,2]-F[:,0])[e]; O.append(q)
o=pd.concat(O); o.to_csv('parts9.csv',index=False); print(o.round(3).to_string())
