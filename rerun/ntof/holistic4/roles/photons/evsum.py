"""evsum.py -- energy bookkeeping event by event: photon sum per thermal capture / Q of the isotope in Geant4 11.2.1 and 11.4.3; and how much the correlation between photons of one capture can matter. -> evsum.csv"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/xs/cap'); import spectra as S; O=[]
import json,glob
for z in (13,26,24,28,29,14,7,5,17,19,6,1):
    Q={a:q for a,_,_,q in S.ISO[z]}
    for v in ('o112','o114'):
        r=[];mu=[];hm=[];h1=[];h2=[];mx=[]
        for l in open(f'{S.H}spectra_g4/{v}/z{z}.csv'):
            if l[0]=='A': continue
            x=l.split(','); a=int(x[0]); q=Q.get(a-1) or Q.get(a); 
            if q is None: continue
            e=np.array(x[4:],float)/1e3; r.append(e.sum()/q); mu.append(len(e)); hm.append((e>3.2).sum()); mx.append(e.max() if len(e) else 0)
        r=np.array(r); hm=np.array(hm); O.append(dict(el=S.SY[z],g4=v,n=len(r),mean=r.mean(),within2=(abs(r-1)<.02).mean(),below09=(r<.9).mean(),above11=(r>1.1).mean(),zero=(r<.01).mean(),mult=np.mean(mu),n_hard=hm.mean(),p2hard=(hm>1).mean()))
O=pd.DataFrame(O)
C=[]
for z in (13,26,24,28,29,14,7,5,17,19,6,1):
    n=S.natural(z,S.CG); C.append(dict(el=S.SY[z],ensdf_mult=n[0].sum(),ensdf_hard=n[0][S.mid>3.2].sum(),ensdf_sumQ=(n[0]*S.mid).sum()/n[1],cover=n[2]))
O=O.merge(pd.DataFrame(C),on='el'); O.to_csv('evsum.csv',index=False); print(O.round(3).to_string())
