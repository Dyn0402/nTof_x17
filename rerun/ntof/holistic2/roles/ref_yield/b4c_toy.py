"""b4c_toy.py -- 12B per gram: rate of the B4C disc (2.5 mm natural B4C) against the capsule wrap. Trigger probability against the electron's start energy comes from Geant4 (b12test); the energy lost in the disc is range-less dE/dx x path. -> b4c_toy.csv"""
import numpy as np,pandas as pd,glob
G='/media/ucla/work/ntof_pass2/holistic2/geant/sim/b12test/'; n=400000; r=np.random.default_rng(1); Q=13.369; m=.511; T=np.linspace(.01,Q-.01,2000); S=np.sqrt(T*T+2*T*m)*(T+m)*(Q-T)**2; S/=S.sum(); E=r.choice(T,n,p=S)
t=pd.concat([pd.read_parquet(f,columns=['event','arm','ke','full','op','ov','tv','tu']).merge(pd.read_parquet(f.replace('tracks','arms'),columns=['event','arm','wall_max','plas_max']),on=['event','arm']) for f in sorted(glob.glob(G+'kt_00?_tracks.parquet'))]); t=t[t.full&(t.op=='Radioactivation')&(t.ov=='He3Cap_CFRP')]; k=t[(t.plas_max>3.2)&(t.wall_max>.285)]; print('ke at',t.ke.describe().round(2).to_dict()); b=np.linspace(0,13.4,28); hs=np.histogram(k.ke,b)[0]; hb=np.histogram(T,b,weights=S)[0]*6e6; P=hs/np.maximum(hb,1); P=P/P[14:24].mean(); print('relative trigger probability by start energy',dict(zip(b[1:].round(1),P.round(2))))
f=lambda e:np.interp(e,(b[1:]+b[:-1])/2,P,left=0); base=f(E).mean(); tv=np.sort(k.tv.to_numpy())
out=[]
for R in (15,25,50):
    x=r.normal(0,9,(n,2)); x=x[(x**2).sum(1)<R*R]; x=np.resize(x,(n,2)); y=r.uniform(-1.25,1.25,n); tn=r.choice(tv,n); ph=r.integers(0,4,n)*np.pi/2+np.arctan(r.choice(k.tu.to_numpy(),n)); d=np.c_[np.cos(ph),np.sin(ph)]; xd=(x*d).sum(1); lh=-xd+np.sqrt(np.maximum(xd**2+R*R-(x**2).sum(1),0)); lz=np.where(tn>0,1.25-y,1.25+y)/np.maximum(abs(tn),1e-3); path=np.minimum(lh,lz)*np.sqrt(1+tn**2); 
    for sc,nm in((1.,'straight'),(1.25,'path x1.25')):
        loss=.43*path*sc; e=f(np.maximum(E-loss+.45,0)).mean()/base; out.append(dict(R_mm=R,path=nm,mean_path=path.mean(),rel_eff=e,in_beam=1-np.exp(-R*R/2/81.)))
O=pd.DataFrame(out); C=157.; B11=29.; W=603.
for n_,w in(('wrap drawn',603.),('wrap x1.7',603*1.7)): O['ratio, '+n_]=(C+B11)*O.rel_eff*O.in_beam/w
print(O.round(3).to_string()); O.to_csv('b4c_toy.csv',index=False)
z=lambda a,ea,b,eb:((a-b)/(1-b),np.hypot(ea,eb*(1-a)/(1-b))/(1-b)); print('measured B4C / capsule, no-target subtracted: %.3f +- %.3f (relative to production)'%z(.314,.034,.154,.014))
for t_,a,e in(('lead a',.72,.07),('lead b',.875,.03)): print(t_,'%.3f +- %.3f'%z(a,e,.154,.014))
