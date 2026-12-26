"""vtime.py -- cathode voltage of B against the time since the last recharge, in classes of the mesh leakage; velocity from pointing (x view, wall-confirmed, ms >= 15) of all tracks after a full recharge (v_after > 28); loss law -dV/dt = a (V/500)^n -> vtime.csv, loss.csv"""
import numpy as np,pandas as pd; from v0 import fit; from gas import *; from scipy.optimize import least_squares
W=[water(33.2/R,700/GAP)]; W=[W[0],max(W[0]-.03,0),W[0]+.05]
C=pd.read_csv('recharges.csv'); full=set(np.round(C.t[C.v_after>28],2)); O=pd.read_parquet('cache/state.parquet',columns=['run','sub','bunch','t','since','Ileak']); O['sub']=O['sub'].astype(str); O['t0']=(O.t-O.since).round(2); O=O[O.t0.isin(full)]; O['I']=O.groupby('t0').Ileak.transform('mean')
b=pd.read_parquet('cache/bc.parquet',columns=['run','sub','bunch','ms','x_local','x_w','wall_B']); b=b[b.wall_B&(b.ms>=15)&(b.x_local.abs()<130)]; b['sub']=b['sub'].astype(str); b=b.merge(O[['run','sub','bunch','since','I']],on=['run','sub','bunch']); e=np.r_[0,4,8,12,16,22,30,40,50,60,75,90,110,135,165,200,250,300,375,450,600,800,1100,1500,2200,3200]; o=[]
for nm,u,v in (('< 0.1',-1,.1),('0.5-1.3',.5,1.3),('1.3-2.5',1.3,2.5),('> 2.5',2.5,9)):
    g0=b[(b.I>=u)&(b.I<v)]
    for lo,hi in zip(e[:-1],e[1:]):
        g=g0[(g0.since>=lo)&(g0.since<hi)]
        if len(g)<250: continue
        f=fit(g.x_local.to_numpy(float),g.x_w.to_numpy(float)*1000); a=f[0]*239.1/R; ea=f[3]*239.1/R
        if ea/a>.05: continue
        V=[float(Vofv(a,w)) for w in W]; o.append(dict(leak=nm,I=g.I.mean(),s=g.since.mean(),n=len(g),v=a,ev=ea,V=V[0],eV=(float(Vofv(a+ea,W[0]))-float(Vofv(a-ea,W[0])))/2,V_dry=V[1],V_wet=V[2]))
T=pd.DataFrame(o); T.to_csv('vtime.csv',index=False); L=[]
for nm,g in T.groupby('leak',sort=False):
    g=g[(g.V>170)]; s,V,eV=g.s.to_numpy(),g.V.to_numpy(),np.hypot(g.eV,8)
    def sol(p,s): V0,a,n=p; k=n-1; return (V0**(-k)+k*a/500**n*s)**(-1/k) if abs(k)>1e-3 else V0*np.exp(-a/500*s)
    r=least_squares(lambda p:(sol(p,s)-V)/eV,[660,2,1.8],bounds=([500,.01,1.001],[760,30,6])); cov=np.linalg.inv(r.jac.T@r.jac); c1=least_squares(lambda p:(p[0]*np.exp(-s/p[1])-V)/eV,[650,200]); d=dict(leak=nm,I=g.I.mean(),V0=r.x[0],rate500=r.x[1],e_rate=cov[1,1]**.5,n=r.x[2],e_n=cov[2,2]**.5,chi2=2*r.cost,npt=len(g),tau_exp=c1.x[1],chi2_exp=2*c1.cost,pA=r.x[1]*340); L.append(d)
    q=T[(T.leak==nm)]; print(nm,[(round(x.s),round(x.V)) for x in q.itertuples()])
L=pd.DataFrame(L); print(L.round(2).to_string()); L.to_csv('loss.csv',index=False)
