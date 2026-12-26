"""b4c.py -- 8Li after pulses on the B4C target (runs 224450-454): triggers in windows without protons (20 ms) against the 8Li index; one-parameter Poisson likelihood, constant = beam-off cosmics (raw, no gain change) -> b4c.csv"""
import numpy as np,glob,pandas as pd
from ev import merge,E_of,pk
from scipy.optimize import minimize_scalar
rows=[];N=[];I={k:[] for k in(.5,.8387/np.log(2),2.5,10.286)}; Eall=[]
P=[np.load(f,allow_pickle=True) for f in sorted(glob.glob('b4c/*.npz'))]; pt=np.concatenate([z['pk_psTime']/1e9 for z in P]); pq=np.concatenate([z['pk_PulseIntensity']/7e12 for z in P]); k=(pt>1e6)&(pq>.05); o=np.argsort(pt[k]); pt,pq=pt[k][o],pq[k][o]
allP=[]
for z in P:
    m=dict(zip(z['pk_BunchNumber'],z['pk_psTime']/1e9)); p=z['P']; allP.append(p); f=lambda n:p[n]
    ok=np.abs(f('dt')-33)<38; b,t,a,ba,pp,w,g=merge(*[f(n)[ok] for n in('bunch',)],f('t_us')[ok]/1e3,f('arm')[ok].astype(int),f('grp')[ok].astype(int),f('bar')[ok].astype(int)-1,f('w')[ok],f('p')[ok]); E=E_of(a,ba,pp)
    for bb in z['bunches']:
        tw=m.get(bb,0)
        if tw<1e6: continue
        d=tw-pt; s=(d>.3)&(d<200); [I[k].append((pq[s]*np.exp(-d[s]/k)).sum()) for k in I]; e=E[b==bb]; N.append([(e>=3.3).sum(),((e>=3.3)&(e<7.5)).sum(),(e>=5).sum()]); Eall+=e.tolist()
N=np.array(N); I={k:np.array(v) for k,v in I.items()}; O=np.load('cube.npz'); o=O['O1'][:,0].sum((0,1))/O['OR'][:,1].sum()/.08; c=[o.sum(),o[:6].sum(),o[3:].sum()+0*o[0]]
p=np.concatenate(allP); dt=p['dt']; print('dt histogram',np.histogram(dt,np.arange(-100,101,20))[0]); print('windows',len(N),'live s',len(N)*.02,'mean 8Li index',I[.8387/np.log(2)].mean().round(3),'counts',N.sum(0),'cosmic exp',(np.array(c)*len(N)*.02).round(1))
L=.02; T8=.8387/np.log(2)
for j,nm in enumerate(('>=3.3','3.3-7.5','>=5')):
    x=I[T8]; f=lambda A:-2*(N[:,j]*np.log(np.maximum((c[j]+A*x)*L,1e-9))-(c[j]+A*x)*L).sum(); g=np.arange(-c[j]/max(x.max(),.01)*.95,400,.25); v=np.array([f(a) for a in g]); b=g[v.argmin()]; ok=g[v<v.min()+1]; up=g[(g>b)&(v>v.min()+2.71)][0]; rows.append(dict(sample=nm,A8_Hz_per_pulse=b,lo=ok.min()-b,hi=ok.max()-b,triggers_per_pulse=b*T8,e_trig=(ok.max()-ok.min())/2*T8,up95=up*T8,sig=max(f(0)-v.min(),0)**.5,dev_7x=f(7*21/T8)-v.min()))
R=pd.DataFrame(rows); R.to_csv('b4c.csv',index=False); print(R.round(2).to_string())
x=I[T8]; print('8Li index: windows above 0.05, 0.1, 0.3:',[(x>v).sum() for v in(.05,.1,.3)],'sorted top',np.sort(x)[-8:].round(2),'expected extra triggers for 7x:',(7*21/T8*x*L).sum().round(1),' CFRP value:',(21/T8*x*L).sum().round(1))
for j,nm in enumerate(('>=3.3','3.3-7.5','>=5')):   # constant free: the plastics had another gain in July
    A=np.arange(-60,600,2.); C=np.geomspace(2,60,120); V=np.array([[-2*(N[:,j]*np.log(np.maximum(cc+a*x,1e-6)*L)-np.maximum(cc+a*x,1e-6)*L).sum() for cc in C] for a in A]).min(1); ok=A[V<V.min()+1]; print(nm,'constant free: A8',A[V.argmin()],'68 %',ok.min(),ok.max(),' 95 % up',A[(V>V.min()+2.71)&(A>A[V.argmin()])].min(),'Hz per pulse; CFRP 17, 7x 121')
