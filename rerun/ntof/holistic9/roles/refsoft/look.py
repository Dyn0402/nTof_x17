import numpy as np,pandas as pd
z=np.load('w.npz'); S=z['S']; run,t,q,n=[z[k] for k in('run','t','q','n')]; W=z['W'].sum(1); B=z['B'].sum(1); print(len(t),(t<1e6).sum())
S2=np.load('../../holistic5/ref5b/src.npz')['S']; tq=np.concatenate([S[S[:,1]>.02,0],S2[S2[:,1]>.02,0]]); qq=np.concatenate([S[S[:,1]>.02,1],S2[S2[:,1]>.02,1]]); o=np.argsort(tq); tq,qq=tq[o],qq[o]
j=np.searchsorted(tq,t-.05)-1; dt=t-tq[np.maximum(j,0)]; w=W[:,3:10].sum(1); 
D=pd.DataFrame(dict(run=run,dt=dt,q=q,n=n,w=w,b=B[:,8:28].sum(1),lq=qq[np.maximum(j,0)]))
print('PKUP q in zero windows',np.percentile(q,[0,1,50,99,100]),(q>.02).sum())
D['bin']=pd.cut(D.dt,[0,.5,1.3,2.5,3.7,5,8,12,20,40,100,300,1200,7200,1e9]); print(D[D.run>=224516].groupby('bin',observed=True).agg(N=('w','size'),w=('w','mean'),b=('b','mean'),n=('n','median'),nmax=('n','max'),nr=('run','nunique')).round(3))
G=D[(D.dt<40)].groupby('run').agg(N=('w','size'),w=('w','mean'),b=('b','mean')); print(G[G.N>20].round(2).T.to_string())
print('intervals',np.unique(np.round(np.diff(tq)[np.diff(tq)<6]/1.2,2),return_counts=True)); print('qhist',np.histogram(qq,np.arange(0,1.6,.1)))
d=np.sort(D.dt[D.dt<20]); print('dt mod 1.2',np.histogram((d/1.2)%1,20)[0])
