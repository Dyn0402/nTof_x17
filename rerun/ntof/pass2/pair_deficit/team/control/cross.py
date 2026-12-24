"""Correlated fraction of second tracks in ANOTHER chamber: rate-fit intercept >= 25 ms, data vs Geant4."""
import pandas as pd, numpy as np, pyarrow.parquet as pq, itertools
E=np.array([25,30,35,40,45,50,55,60,67,75.]); ARMS='ABCD'
def fit(ms,hit,w=None):
    i=np.digitize(ms,E)-1; ok=(i>=0)&(i<9); i=i[ok]; h=hit[ok]
    n=np.bincount(i,minlength=9); k=np.bincount(i,h,minlength=9); f=k/n; e=np.sqrt(np.maximum(k,1))/n; rho=n/np.diff(E)
    X=np.c_[np.ones(9),rho]; W=1/e**2; C=np.linalg.inv(X.T@(X*W[:,None])); b=C@X.T@(W*f); chi=((f-X@b)**2*W).sum()
    return n.sum(),k.sum()/n.sum(),b[0],C[0,0]**.5,b[1]*np.average(rho,weights=n),chi
t=pq.read_table('tracks.parquet',columns=['ev','arm','ms','g'],filters=[('g','=',True),('ms','>=',25.)]).to_pandas()
t['arm']=t.arm.astype(str)
M=t.groupby(['ev','arm']).size().unstack(fill_value=0); ms=t.groupby('ev').ms.first().reindex(M.index).to_numpy()
M.assign(ms=ms).to_parquet('mult_late.parquet'); print('events',len(M)); print((M>0).sum())
# geant4
g=pd.read_parquet('g4_tracklike.parquet',columns=['file','event','armL','tu','tv','trig_arms','op','cap','parent'])
g=g[(g.trig_arms!=0)]; acc=(g.tu.abs()<.5)&(g.tv.abs()<.5)
a=g[acc]; b=g[(g.armL=='B')]
GM=a[a.armL!='B'].groupby(['file','event','armL']).size().unstack(fill_value=0)
GB=a[a.armL=='B'].groupby(['file','event']).size().rename('B'); GM=GM.join(GB,how='outer').fillna(0)
rows=[]
for x,y in itertools.product('ACD','ABCD'):
    s=M[x]>0; h=(M[y]>=(2 if x==y else 1))[s].to_numpy(float); n,f,I,e,acc_,chi=fit(ms[s],h)
    G=GM[GM[x]>0]; k=(G[y]>=(2 if x==y else 1)).sum(); r=k/len(G)
    rows.append(dict(first=x,second=y,n=n,frac=f*100,a=I*100,a_err=e*100,acc_mean=acc_*100,chi2_7=chi,g4_k=k,g4=r*100,g4_err=r*100/np.sqrt(max(k,1)),raw_ratio=I/r,ratio_err=I/r*np.hypot(e/I,1/np.sqrt(max(k,1)))))
R=pd.DataFrame(rows); R.to_csv('cross.csv',index=False); print(R.round(3).to_string())
