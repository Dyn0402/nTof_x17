"""a5: whole |dt| spectrum of own pairs = alpha x late spectrum + beta x unrelated spectrum; three shapes of the unrelated time density"""
import pandas as pd,numpy as np
from scipy.optimize import minimize
D=pd.read_parquet('cl/early_tracks.parquet'); D=D[D.ms>=8]; D['pl']=D.point_like.fillna(False).astype(bool); Bd=np.r_[np.arange(0,601,60),780]; B=np.arange(-240,661,60); rng=np.random.default_rng(1); O=[]; REAL={'A':.00307,'C':.00359}; X={'A':(1.2839,.2353),'C':(1.0512,.1454)}
for a in 'AC':
    g=D[(D.arm==a)&D.own]; ev=g.drop_duplicates(['tag','event_id']).ms; g=g[~g.pl]; n=g.groupby(['tag','event_id']).ms.transform('size'); p=g[n==2].sort_values(['tag','event_id']); t=p.t_arr_ns.to_numpy().reshape(-1,2); ms=p.ms.to_numpy()[::2]; dt=abs(t[:,0]-t[:,1]); one=g[(n==1)&(g.ms<14)].t_arr_ns.to_numpy(); s=D[(D.arm==a)&~D.own&~D.pl]; h=lambda m:np.histogram(s.t_arr_ns[m],B)[0].astype(float); E,Lt=h(s.ms<14),h(s.ms>40); Lc=Lt-Lt[8:12].mean()*np.r_[.3,np.ones(len(Lt)-1)]; Lc=np.clip(Lc,0,None); Lc[8:]=0
    S={}; f=np.ones(len(E))*E[8:12].mean(); f[0]*=.4; f[12:]=E[12:]; f[0:2]=0; S['flat from -120 (role)']=f
    f=np.ones(len(E))*E[8:12].mean(); f[0]=E[0]; f[12:]=E[12:]; S['flat from -200']=f
    k=np.clip((E[3]-(E[1]+E[8])/2)/Lc[3],0,None); f=E.copy(); f[2:8]=np.interp(np.arange(2,8),[1,8],[E[1]-0,E[8]]); S['falling, joined through']=f
    S['silent tracks as seen (upper)']=E
    late=np.histogram(dt[ms>40],Bd)[0].astype(float); Nl=(ev>40).sum()
    for nm,f in S.items():
        c=rng.choice(len(f),400000,p=f/f.sum()); tt=B[c]+60*rng.random(400000); m=np.histogram(abs(rng.choice(one,400000)-tt),Bd)[0]; m=m/m.sum()
        lat=late-m*late[5:].sum()/m[5:].sum()*.9; lat=np.clip(lat,0,None); real=lat/lat.sum()
        for lo,hi in ((8,10),(8,12),(12,25)):
            k=(ms>=lo)&(ms<hi); y=np.histogram(dt[k],Bd)[0]; N=((ev>=lo)&(ev<hi)).sum()
            nll=lambda q:(lambda mu:(mu-y*np.log(np.maximum(mu,1e-9))).sum())(abs(q[0])*real+abs(q[1])*m); r=minimize(nll,[y.sum()*.5,y.sum()*.5],method='Nelder-Mead',options=dict(maxiter=4000,xatol=.01,fatol=1e-4)); A,U=abs(r.x); mu=A*real+U*m; ch=((y-mu)**2/np.maximum(mu,1)).sum(); J=np.c_[real,m]; V=np.linalg.inv((J/mu[:,None]).T@J); O.append(dict(arm=a,shape=nm,lo=lo,hi=hi,real=100*A/N,err=100*V[0,0]**.5/N,unrel=100*U/N,chi2=ch,ndf=len(y)-2,late_ref=100*lat.sum()/Nl))
o=pd.DataFrame(O); o.to_csv('dtfit.csv',index=False); print(o.round(3).to_string())
for (lo,hi,nm),z in o.groupby(['lo','hi','shape'],sort=False): z=z.set_index('arm'); print(lo,hi,nm,'C-A %.2f +- %.2f'%(z.real.C-z.real.A,np.hypot(z.err.A,z.err.C)))
