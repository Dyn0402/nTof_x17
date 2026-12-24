"""second-arm activity seen by the WALL alone (no Micromegas): correlated fraction by rate fit, and P(track in y | wall y fired, first track in x)"""
import pandas as pd, numpy as np, pyarrow.parquet as pq
E=np.array([25,30,35,40,45,50,55,60,67,75.])
def fit(ms,hit):
    i=np.digitize(ms,E)-1; ok=(i>=0)&(i<9); i=i[ok]; h=hit[ok]; n=np.bincount(i,minlength=9); k=np.bincount(i,h,minlength=9); f=k/n; e=np.sqrt(np.maximum(k,1))/n; rho=n/np.diff(E)
    X=np.c_[np.ones(9),rho]; W=1/e**2; C=np.linalg.inv(X.T@(X*W[:,None])); b=C@X.T@(W*f); return 100*k.sum()/n.sum(),100*b[0],100*C[0,0]**.5
t=pq.read_table('tracks.parquet',columns=['ev','arm','ms','g']+[f'{k}_{a}' for k in('coinc','wall') for a in 'ABCD'],filters=[('ms','>=',25.),('g','=',True)]).to_pandas(); t['arm']=t.arm.astype(str)
M=t.groupby(['ev','arm']).size().unstack(fill_value=0); F=t.drop(columns=['arm','g']).groupby('ev').first(); 
for x in 'ACD':
    s=((M[x]>0)&(F[f'coinc_{x}']==True)).to_numpy(); m=F.ms.to_numpy()[s]
    for y in 'ABCD':
        if x==y: continue
        w=(F[f'wall_{y}']==True).to_numpy()[s]; tr=(M[y]>0).to_numpy()[s]; c=(F[f'coinc_{y}']==True).to_numpy()[s]
        r=fit(m,w.astype(float)); r2=fit(m,(w&~c).astype(float)); r3=fit(m,(w&tr).astype(float)); r4=fit(m,tr.astype(float))
        print(f'{x}->{y} n={s.sum()} wall {r[0]:.3f} corr {r[1]:.3f}+-{r[2]:.3f} | wall no plastic corr {r2[1]:.3f}+-{r2[2]:.3f} | wall&track corr {r3[1]:.3f}+-{r3[2]:.3f} | track corr {r4[1]:.3f}+-{r4[2]:.3f} | P(track|wall) {tr[w].mean():.3f}  P(wall|track) {w[tr].mean():.3f}')
