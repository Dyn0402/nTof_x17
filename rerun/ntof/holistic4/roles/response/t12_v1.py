"""t12.py -- closure on 12B, outside the fit: late single tracks (>34 ms) against Geant4 12B with the tube law; only k (compared with the gamma lines) and the width a,b are free. Same histograms and chi2 as spec/rfit.py. -> trk12b.csv"""
import os,sys; import pandas as pd,numpy as np; H=os.getcwd()+'/'; import s5; sys.argv=['x','2','K']; os.chdir('../spec'); import rfit as F; from rfit import *; os.chdir(H); K_=pd.read_csv('kprod.csv').set_index('bar')
L=pd.read_parquet('/media/dylan/data/x17/holistic2/escale/lt.parquet'); L=L[L.ms>34]; L['path']=np.sqrt(1+L.tanx**2+L.tany**2); M=pd.read_parquet('../spec/simtr.parquet'); M['path']=np.sqrt(1+M.tu**2+M.tv**2); SPc=pd.read_csv('../spec/resp_2_K.csv').set_index('bar'); O=[]
for h in(2,0,1):
    for b in BARS:
        D=prep(b,L if h==2 else L[L.run%2==h],M); f0=F.f; F.f=lambda x,p,shp:s5.law(p[0]*np.asarray(x),b,s5.VP[b],'F')
        def g(q): return 1e9 if not(.7<q[0]<1.4 and 0<=abs(q[1])<.5 and abs(q[2])<.3) else chi_t((q[0]*K_.k[b],0,0),(abs(q[1]),abs(q[2])),D,'K')+((abs(q[1])-.18)/.05)**2
        r=min((minimize(g,s,method='Nelder-Mead',options=dict(maxiter=300,fatol=.1,xatol=5e-4,initial_simplex=[s,[s[0]*1.03,s[1],s[2]],[s[0],s[1]+.03,s[2]],[s[0],s[1],s[2]+.03]])) for s in([1.,.2,.05],[1.03,.16,.1])),key=lambda r:r.fun); c1=chi_t((K_.k[b],0,0),(abs(r.x[1]),abs(r.x[2])),D,'K'); F.f=f0
        O.append(dict(half=h,bar=b,k_trk=r.x[0],a=abs(r.x[1]),b=abs(r.x[2]),chi2=r.fun,nb=31*len(D),chi2_kgamma=c1,chi2_spec=SPc.x_trk[b],hydrogen=K_['H 1.99'][b])); 
O=pd.DataFrame(O); O.to_csv('trk12b.csv',index=False); print(O.round(3).to_string())
