"""src.py <mode> <seed> <N> -- photon sources at own-chosen capture points (pts_3he of refcap10, not H). modes: one (single photon 4-9.5 MeV flat, points .06-1.3 m), onefar (single, .6-3 m), mix (full measured cascade of the element of the point, .06-1.3 m), cap (Al cascades in the capsule), cl / fe / al (that element at the near points .06-.6 m), h (2.223 MeV, near+mid H points)
points drawn W x (r/300 mm)^-1.5, weight kept"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'../coinc10'); mo,sd,N=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/refcoinc10/run/'
P=pd.read_parquet('../refcap10/pts_3he.parquet'); D=np.sqrt(P.x**2+P.y**2+P.z**2).to_numpy(); H=(P.Z==1).to_numpy(); cap=P['name'].astype(str).str.startswith('He3Cap').to_numpy()
m={'one':~H&~cap&(D<1300),'onefar':~H&(D>600)&(D<3000),'mix':~H&~cap&(D<1300),'cap':cap&(P.Z==13).to_numpy(),'h':H&(D<1300),'onen':~H&~cap&(D<600)}.get(mo,~H&~cap&(D<600)); P=P[m].reset_index(drop=True); D=D[m]; W=P.W.to_numpy(); r=np.random.default_rng(sd*100+len(mo)); q=W*(np.maximum(D,300)/300)**({'onefar':-3,'onen':0}.get(mo,-1.5)); q/=q.sum(); i=r.choice(len(P),N,p=q); w=W[i]/(N*q[i]); X=P[['x','y','z','t']].to_numpy()[i]; Z=P.Z.to_numpy()[i]; ph=[None]*N
if mo in('one','onefar','onen'): ph=[np.array([e]) for e in r.uniform(5.5 if mo=='onen' else 4,9.5,N)]
elif mo=='h': ph=[np.array([2.2233])]*N
else:
    import lev; fz={'cl':17,'fe':26,'al':13,'cap':13}.get(mo)
    if fz: Z=np.full(N,fz)
    for z in np.unique(Z):
        k=np.flatnonzero(Z==z)
        try: L=lev.cascades(int(z),min(60000,10*len(k)+100),r)
        except Exception as e: print('no scheme',z,repr(e)[:60]); L=lev.g4(z)
        for a,b in zip(k,r.integers(0,len(L),len(k))): ph[a]=L[b][L[b]>.05]
k=np.array([len(p)>0 for p in ph])
with open(f'{B}s_{mo}_{sd}.bin','wb') as f:
    for a in np.flatnonzero(k): f.write(np.r_[X[a],len(ph[a]),ph[a]].astype('<f4').tobytes())
np.savez(f'{B}s_{mo}_{sd}.npz',w=w[k],Z=Z[k],pt=i[k],D=D[i][k],X=X[k,:3],E=np.array([p.max() if len(p) else 0 for p in ph])[k]); print('N',k.sum(),'points',len(P))
