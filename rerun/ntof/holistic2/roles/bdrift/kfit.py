"""kfit.py -- decay speed k of every recharge (likelihood of the x-view speeds, common curve v(k t)), against B's leakage current and the proton rate -> kfit.csv"""
import json,numpy as np,pandas as pd
P=json.load(open('hmm_params.json')); NU=46; U=np.linspace(0,np.log(76),NU); A=20*(np.exp(U)-1); V=np.array(P['v']); Sg=np.array(P['s'])
C=pd.read_csv('recharges.csv'); C=C[(C.v_after>24)]; tt=C.t.to_numpy(); O=pd.read_parquet('cache/state.parquet',columns=['run','t','pi','Ileak']).sort_values('t'); ot=O.t.to_numpy(); cp=np.r_[0,np.cumsum(O.pi.fillna(0))]/1e13; ci=np.r_[0,np.cumsum(O.Ileak)]
d=pd.read_parquet('cache/bs.parquet',columns=['run','t','ms','wall_B','x_local','x_w']); d=d[d.wall_B&(d.ms>=15)&(d.x_local.abs()<150)].sort_values('t'); dt=d.t.to_numpy(); u=(d.x_local.to_numpy(float)-13)/239.1; w=d.x_w.to_numpy(float)*1000
Al=pd.read_csv('recharges.csv').t.to_numpy(); K=np.exp(np.linspace(np.log(.02),np.log(5),111)); o=[]
for r,t in zip(C.run,tt):
    n=Al[Al>t+1]; e=min(n[0]-2 if len(n) else 1e18,t+1500); i,j=np.searchsorted(dt,[t,e]); p,q=np.searchsorted(ot,[t,e])
    if j-i<40 or q-p<20: continue
    s=dt[i:j]-t; gap=np.diff(ot[p:q]).max(); a=K[:,None]*s[None]; v=np.interp(a,A,V); sg=np.interp(a,A,Sg); z=(w[None,i:j]-v*u[None,i:j])/sg; L=np.log(.88*np.exp(-.5*z*z)/(sg*2.507)+.12/60).sum(1); m=L.argmax(); ok=K[L>L[m]-.5]
    T=min(e-t,2*100/K[m]); y=np.searchsorted(ot,t+T); o.append((r,t,e-t,j-i,K[m],np.log(ok[-1]/ok[0])/2+.03,(cp[y]-cp[p])/T,(ci[y]-ci[p])/max(y-p,1),gap))
F=pd.DataFrame(o,columns='run t dur n k ek rate I gap'.split()); F.to_csv('kfit.csv',index=False); F=F[(F.gap<60)&(F.ek<.4)]; print(len(F))
print('k (1 = 660 V -> 250 V in ~110 s) against leakage:'); 
for a,b in ((-1,.06),(.06,.3),(.3,.8),(.8,1.2),(1.2,1.8),(1.8,2.5),(2.5,3.2),(3.2,5)): g=F[(F.I>=a)&(F.I<b)]; print(f'  I {g.I.mean():.2f} uA  k {np.exp(np.log(g.k).mean()):.3f} +- {np.log(g.k).std()/max(len(g),1)**.5*np.exp(np.log(g.k).mean()):.3f} spread {np.log(g.k).std():.2f} (stat {g.ek.median():.2f}) n={len(g)} rate {g.rate.mean():.3f}')
for nm,g in (('floor I<0.06',F[F.I<.06]),('I 0.8-1.4',F[F.I.between(.8,1.4)]),('I>2',F[F.I>2])):
    q=np.quantile(g.rate,[0,1/3,2/3,1]); print(nm,'by proton rate [1e13/s]:',[f'{h.rate.mean():.3f}: {np.exp(np.log(h.k).mean()):.3f}+-{np.log(h.k).std()/len(h)**.5*np.exp(np.log(h.k).mean()):.3f}' for x,y in zip(q[:-1],q[1:]) for h in [g[(g.rate>=x)&(g.rate<=y)]]],'corr(ln k,rate)',round(np.corrcoef(np.log(g.k),g.rate)[0,1],2),'corr(ln k,I)',round(np.corrcoef(np.log(g.k),g.I)[0,1],2))
import numpy.linalg as la
M=np.c_[np.maximum(F.I,0),F.rate,np.ones(len(F))]; W=1/np.hypot(F.ek,.25)/F.k; c,res,_,_=la.lstsq(M*W.to_numpy()[:,None],F.k*W,rcond=None); print('k = %.3f*I[uA] + %.3f*rate[1e13 p/s] + %.3f'%tuple(c))
M=M[:,:2]; c=la.lstsq(M*W.to_numpy()[:,None],F.k*W,rcond=None)[0]; print('no constant:',c.round(3))
