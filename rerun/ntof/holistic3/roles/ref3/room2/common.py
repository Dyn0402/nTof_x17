"""common.py -- can one number bring the six ratios to 1? Errors per target: line scale 2 % (soft and hard together), hard-end linearity 5 % (hard only, 80 % common), counting of data and Geant4, 2 % pile-up/time window; common flux 7 % is NOT in the errors when the flux is the free number, else it is."""
import numpy as np,pandas as pd,sys; from scipy.optimize import minimize; R=pd.read_csv('ratio.csv'); arms=sys.argv[1] if len(sys.argv)>1 else 'ABCD'; R=R[R.bar.str[0].isin(list(arms))]
T=R.groupby(['per','w']).sum(numeric_only=True); em=R.groupby(['per','w']).em.apply(lambda v:(v**2).sum()**.5); per=['none','B4C','3He']; idx=[(p,w) for w in('soft','hard') for p in per]
sc=np.array([.95,1.,1.05,1.2]); D=np.array([[T.loc[i,f'd1_{s}'] for s in('0.95','1.0','1.05','1.2')] for i in idx]); M=np.array([T.loc[i,'mc'] for i in idx]); eM=np.array([em.loc[i] for i in idx]); d0=D[:,1]; sl=(D[:,2]-D[:,0])/.1   # d counts per unit scale
C=np.zeros((6,6))
for n in range(3):
    v=np.zeros(6); v[n]=sl[n]*.02; v[n+3]=sl[n+3]*.02; C+=np.outer(v,v); C[n+3,n+3]+=(sl[n+3]*.0224)**2
v=np.zeros(6); v[3:]=sl[3:]*.045; C+=np.outer(v,v); v=np.zeros(6); v[:3]=sl[:3]*.02; v[3:]=sl[3:]*.02; C+=np.outer(v,v); C+=np.diag(eM**2*1.5**2+(.02*d0)**2); Fl=np.outer(.07*d0,.07*d0)
C=C/np.outer(d0,d0); Fl=np.full((6,6),.07**2)
print('arms',arms,'ratios soft/hard none B4C 3He',(d0/M).round(2),'errors',(np.sqrt(np.diag(C))*d0/M).round(2),'(flux 7 % common apart)')
def rep(nm,pred,p0,cov):
    I=np.linalg.inv(cov); r=lambda p:np.log(np.maximum(d0/np.maximum(pred(p),1e-3),1e-3)); f=lambda p:r(p)@I@r(p); q=min((minimize(f,np.array(p0)*s,method='Nelder-Mead',options=dict(maxiter=8000,xatol=1e-6,fatol=1e-6)) for s in(1,1.3,.7)),key=lambda q:q.fun); print(f'{nm:46s} chi2 {q.fun:6.1f} / {6-len(p0)}  p',q.x.round(3),' left',(d0/pred(q.x)).round(2)); return q
sig=np.array([M[k] for k in range(6)]); s6=np.array([1,1,1,0,0,0.]); h6=1-s6
rep('nothing',lambda p:M,[],C+Fl) if 0 else print('nothing: chi2 %.1f / 6'%(np.log(d0/M)@np.linalg.inv(C+Fl)@np.log(d0/M)))
rep('one flux factor',lambda p:M*p[0],[1.4],C)
g=lambda s:np.array([np.interp(s,sc,D[k])/d0[k] for k in range(6)]); 
for s in(1.,1.2,1.35):
    pass
from scipy.interpolate import interp1d
def scale(p): return M/np.array([np.exp(interp1d(np.log(sc),np.log(D[k]),fill_value='extrapolate')(np.log(p[0])))/d0[k] for k in range(6)])
rep('one scale factor (data mV/MeV x s)',scale,[1.3],C+Fl); rep('flux and scale',lambda p:p[1]*scale(p),[1.2,1.2],C)
rep('one flux factor + one hard-only factor (=2 f.)',lambda p:M*(p[0]*s6+p[1]*h6),[1.3,2.2],C)
if 0: rep('one soft and one hard factor',lambda p:M*(p[0]*s6+p[1]*h6),[1.3,2.2],C)
A=dict(room=np.array([360,445,1170.]),setup=np.array([4.7,14.,67.6]),const=np.ones(3)*100)
for n in A: rep(f'extra captures ~ {n} (soft, hard yields)',lambda p:M+np.r_[A[n]*p[0],A[n]*p[1]],[.4,.5],C+Fl)
rep('  one extra yield, hard/soft fixed 1.0, ~ room',lambda p:M+np.r_[A['room'],A['room']]*p[0],[.4],C+Fl)

M2=M.copy()
rep('extra ~ a room + b setup, soft and hard (4 par)',lambda p:M+np.r_[A['room']*p[0]+A['setup']*p[1],A['room']*p[2]+A['setup']*p[3]],[.3,1.,.3,3.],C+Fl)
for w,(k,l) in dict(soft=(0,3),hard=(3,6)).items():
    c=C[k:l,k:l]; I=np.linalg.inv(c); u=np.log(d0/M)[k:l]; m=(I@u).sum()/I.sum(); print(w,'common factor alone %.2f +- %.2f chi2 %.1f / 2'%(np.exp(m),np.exp(m)*I.sum()**-.5,(u-m)@I@(u-m)))
fH=np.array([.518,.645,.709,0,0,0])   # hydrogen share of Geant4's windows, comp.py
rep('non-hydrogen captures x p, hydrogen x 1',lambda p:M*(fH+(1-fH)*p[0]),[2.],C+Fl); rep('non-hydrogen x p, hydrogen x q',lambda p:M*(fH*p[1]+(1-fH)*p[0]),[2.,.9],C+Fl)
v=np.zeros((6,6))
for n in range(3):
    u=np.zeros(6); u[[n,n+3]]=.10; v+=np.outer(u,u)
print('-- with 10 % per target for wrap, holder, room (assumed)'); C=C+v
rep('one flux factor',lambda p:M*p[0],[1.4],C); rep('one scale factor',scale,[1.3],C+Fl); rep('non-hydrogen x p, hydrogen x 1',lambda p:M*(fH+(1-fH)*p[0]),[2.],C+Fl); rep('non-hydrogen x p, hydrogen x q',lambda p:M*(fH*p[1]+(1-fH)*p[0]),[2.,.9],C+Fl); rep('extra captures ~ room (soft, hard yields)',lambda p:M+np.r_[A['room']*p[0],A['room']*p[1]],[.4,.5],C+Fl)
