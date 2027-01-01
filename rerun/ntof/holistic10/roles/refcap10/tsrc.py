"""tsrc.py <seed> <N> [near] -- full cascades (measured lines, own reading; every line drawn with its intensity) from own capture points of ALL source energies, 2.8-20 ms, no H, 3He target; steering W x p^.75 with p falling with the distance from the set-up. near: only points within 1.3 m outside the capsule"""
import sys,numpy as np,pandas as pd; from fan import Ms,Gs,ISO,H; import os
sd,N=int(sys.argv[1]),int(sys.argv[2]); near='near' in sys.argv; B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/refcap10/run/'; P=pd.read_parquet(B+'pts_3he.parquet'); P=P[(P.Z!=1)&(P.t>2.8e6)].reset_index(drop=True); D=np.sqrt(P.x**2+P.y**2+P.z**2).to_numpy(); cap=P['name'].str.startswith('He3Cap').to_numpy()
p=np.interp(D,[0,200,300,400,600,1000,2000,5000,1e4],[4e-4,3.5e-4,2.5e-4,1.5e-4,7e-5,5e-5,8e-6,1.2e-6,2e-7]); p[cap]*=1.5; W=P.W.to_numpy(); q=W*p**.75
if near: q=np.where((D<1300)&~cap&(P.reg>0),q,0.)
q/=q.sum(); r=np.random.default_rng(sd); i=r.choice(len(P),N,p=q); w=W[i]/(N*q[i]); Z=P.Z.to_numpy()[i]; ph=np.empty(N,object); mid=np.arange(.005,12.,.01)
for z in np.unique(Z):
    m=np.flatnonzero(Z==z)
    if z==13:                                     # aluminium: complete cascades of the production list
        L=[np.array(l.split(',')[4:],float)/1e3 for l in open(f'{H}spectra_g4/o114/z13.csv') if l[0]!='A' and len(l.split(','))>4]
        for a,b in zip(m,r.integers(0,len(L),len(m))): ph[a]=L[b][L[b]>.25]
        continue
    h=Ms(int(z)) if z in ISO else None
    if h is None: h=Gs(int(z)) if os.path.exists(f'{H}spectra_g4/o114/z{z}.csv') else Gs(26)
    k=(h>0)&(mid>.25); E,I=mid[k],h[k]
    for s in range(0,len(m),20000):
        y=r.random((len(m[s:s+20000]),len(E)))<I
        for a,b in zip(m[s:s+20000],y): ph[a]=E[b]
k=np.array([len(b)>0 for b in ph]); x=P[['x','y','z','t']].to_numpy(); o=f'{B}src_t_{sd}'
with open(o+'.bin','wb') as f:
    for a in np.flatnonzero(k): f.write(np.r_[x[i[a]],len(ph[a]),ph[a]].astype('<f4').tobytes())
np.savez(o+'.npz',w=w[k],Z=Z[k],reg=P.reg.to_numpy()[i][k],t=x[i,3][k],pt=i[k],lo=P.lo.to_numpy()[i][k],xyz=x[i][k,:3],cap=cap[i][k]); print('N',k.sum(),'points',len(P),'used',len(np.unique(i)),'sum w %.4g true %.4g'%(w.sum(),W[q>0].sum()))
