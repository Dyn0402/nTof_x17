"""csrc.py <M|G> <seed> <N> -- complete cascades from own points within 1.3 m (3He target, all elements but H, 1-20 ms), points drawn as in fsrc.py; the same seed gives the same points for M and G"""
import sys,numpy as np,pandas as pd,os; from fan import Ms,Gs,ISO,H
s_,sd,N=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/refcap10/run/'; P=pd.read_parquet(B+'pts_3he.parquet'); P=P[(P.Z!=1)&(np.sqrt(P.x**2+P.y**2+P.z**2)<1300)].reset_index(drop=True); R=pd.read_parquet(B+'room_3he.parquet'); R=R[(R.Z!=1)&(R[['p0','p1']].max(1)>2.8)&(np.sqrt(R.x**2+R.y**2+R.z**2)<1300)]; r=np.random.default_rng(sd)
cell=lambda d,s:(np.floor(d.x/s).astype(int)*4000000+np.floor(d.y/s).astype(int)*2000+np.floor(d.z/s).astype(int))
W=P.W.to_numpy(); er=P.reg.map(R.groupby('reg').w.sum()/P.groupby('reg').W.sum()).fillna(0).to_numpy(); c=cell(P,250.); hc=R.w.groupby(cell(R,250.)).sum(); cc=P.W.groupby(c).sum(); a=(hc.reindex(cc.index).fillna(0)+.3*pd.Series(W*er).groupby(c.to_numpy()).sum().reindex(cc.index))/cc; ef=c.map(a).to_numpy(); bo=np.where(P.Z==13,1.,2.); q=W*(.7*ef+.3*er)*bo; q/=q.sum(); i=r.choice(len(P),N,p=q); w=W[i]/(N*q[i]); Z=P.Z.to_numpy()[i]; ph=np.empty(N,object); mid=np.arange(.005,12.,.01)
def lst(z): return [np.array(l.split(',')[4:],float)/1e3 for l in open(f'{H}spectra_g4/o114/z{z}.csv') if l[0]!='A' and len(l.split(','))>4]
for z in np.unique(Z):
    m=np.flatnonzero(Z==z); have=os.path.exists(f'{H}spectra_g4/o114/z{z}.csv'); h=Ms(int(z)) if s_=='M' and z!=13 and z in ISO else None
    if h is None:
        L=lst(z if have else 26)
        for a,b in zip(m,r.integers(0,len(L),len(m))): ph[a]=L[b][L[b]>.25]
        continue
    k=(h>0)&(mid>.25); E,I=mid[k],h[k]
    for s in range(0,len(m),20000):
        y=r.random((len(m[s:s+20000]),len(E)))<I
        for a,b in zip(m[s:s+20000],y): ph[a]=E[b]
k=np.array([len(b)>0 for b in ph]); x=P[['x','y','z','t']].to_numpy(); o=f'{B}src_c{s_}_{sd}'
with open(o+'.bin','wb') as f:
    for a in np.flatnonzero(k): f.write(np.r_[x[i[a]],len(ph[a]),ph[a]].astype('<f4').tobytes())
np.savez(o+'.npz',w=w[k],Z=Z[k],reg=P.reg.to_numpy()[i][k],pt=i[k],lo=P.lo.to_numpy()[i][k]); print('N',k.sum(),'points',len(P),'sum w %.4g true %.4g'%(w.sum(),W.sum()))
