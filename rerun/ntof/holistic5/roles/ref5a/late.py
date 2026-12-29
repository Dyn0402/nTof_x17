"""late.py -- 224570 (3He), 1-79 ms: steady level from bunch size (steady = per bunch, beam part = per proton), 12B from the 50-79 ms part after that level, captures left, against Geant4. Own reduction st_224570.npz."""
import numpy as np,pandas as pd
z=np.load('st_224570.npz'); T,W=z['TE'],z['WE']; dT=np.diff(T); wn=dict(low=(0,2),soft=(0,1),step=(1,2),hard=(3,5),top=(5,6)); tau=29.14; ex=lambda a,b:tau*(np.exp(-a/tau)-np.exp(-b/tau)); G=pd.read_csv('prod.csv')
def bybar(k):
    n=np.zeros((2,len(dT)));v=n.copy(); par=0;pv=0; k0,k1=wn[k]; A=[]
    for a in 'ABCD': A.append((z['H'+a][:,:,:,k0:k1].sum((0,3)),z['Q'+a],z['N'+a]))
    return A
for k in wn:
    A=bybar(k); s=np.zeros(len(dT)); c=s.copy(); vc=s.copy(); tot=s.copy(); vt=s.copy()
    for H,Q,N in A:   # H_i = s Q_i + c N_i
        M=np.array([[Q[0],N[0]],[Q[1],N[1]]]); I=np.linalg.inv(M); x=I@H; V=(I**2)@H; s+=x[0]; c+=x[1]; vc+=V[1]; tot+=H.sum(0)/Q.sum(); vt+=H.sum(0)/Q.sum()**2
    # level per bunch and ms, four time blocks
    b=[(12,17),(17,21),(21,25),(9,25)]; print('\n'+k,'steady level per bunch per ms (four arms):',[f'{T[i]:.0f}-{T[j]:.0f}: {c[i:j].sum()/dT[i:j].sum():.3f}+-{vc[i:j].sum()**.5/dT[i:j].sum():.3f}' for i,j in b])
    NQ=np.mean([N.sum()/Q.sum() for _,Q,N in A]); L=c[9:].sum()/dT[9:].sum()*NQ; eL=vc[9:].sum()**.5/dT[9:].sum()*NQ
    # 12B + level fitted 50(52)-79 as slow, against level fixed by the bunch size
    j=slice(19,25); a=np.array([ex(p,q) for p,q in zip(T[19:25],T[20:26])]); d=dT[j]; y=tot[j]; w=1/vt[j]; M=np.array([[np.sum(a*a*w),np.sum(a*d*w)],[np.sum(a*d*w),np.sum(d*d*w)]]); C=np.linalg.inv(M); f=C@np.array([np.sum(a*y*w),np.sum(d*y*w)]); print('  fit 52-79: 12B %.2f+-%.2f /ms at t=0, level %.3f+-%.3f per 7e12 per ms; level from bunches %.3f+-%.3f'%(f[0],C[0,0]**.5,f[1],C[1,1]**.5,L,eL))
    B2=np.sum((y-L*d)*a*w)/np.sum(a*a*w)
    for i0,i1 in((8,9),(9,11),(11,13),(13,16),(16,19)):
        aa=ex(T[i0],T[i1]); dd=T[i1]-T[i0]; t=tot[i0:i1].sum(); s1=t-f[0]*aa-f[1]*dd; e1=np.sqrt(vt[i0:i1].sum()+np.array([aa,dd])@C@np.array([aa,dd])); s2=t-B2*aa-L*dd; print(f'  {T[i0]:.1f}-{T[i1]:.1f}: total {t:.2f}  captures, fit {s1:.2f}+-{e1:.2f}  | bunch level {s2:.2f}  | 12B only up to {t-aa*y.sum()/a.sum():.2f}')
