"""al28fit.py -- 28Al amplitude in the singles of windows without protons: which choice moves it (run constants, 10 s component, start of the run) -> al28fit.csv"""
import numpy as np,glob,itertools,pandas as pd
R=[]
for f in sorted(glob.glob('../yields/z2/zero_*.npz')):
    r=int(f[-10:-4])
    if r==224529: continue
    z=np.load(f); P=z['P']; pt=z['pk_psTime']/1e9; q=z['pk_PulseIntensity']; b=z['pk_BunchNumber']; good=pt>1e6; k=good&(q>1e11); lt=np.sort(pt[k]); lq=q[k][np.argsort(pt[k])]/7e12; t0=pt[good].min(); m=dict(zip(b[good],pt[good]))
    s=(P['p']>112)&(P['w']>=26)&(abs(P['dt']-34)<12); nt=np.bincount(P['bunch'][s],minlength=20000)
    for i,bb in enumerate(z['bunches']):
        if bb not in m: continue
        t=m[bb]; a=lt<t
        if not a.any(): continue
        d=t-lt[a]; o=dict(run=r,b=bb,tr=t-t0,gap=d.min(),n=nt[bb],**{'A%g'%tau:(lq[a]*np.exp(-d/tau)).sum() for tau in(1.2117,10.29,194.5)})
        for j,A in enumerate('ABCD'): o['w15'+A]=z['WBN'][j,0,i]; o['w40'+A]=z['WBN'][j,1,i]; o['p50'+A]=z['PBN'][j,:,i].sum()
        R.append(o)
G=pd.DataFrame(R); G=G[G.n<=10].reset_index(drop=True)
for v in('w15','w40','p50'): G[v]=G[[v+a for a in 'ABCD']].sum(axis=1)
def fit(y,X):
    X=X*.08; w=y.mean()+0*y
    for _ in range(30): C=np.linalg.inv((X/w[:,None]).T@X); b=C@((X/w[:,None]).T@y); w=np.maximum(X@b,.3)
    c=((y-w)**2/w).sum()/(len(y)-len(b)); return b,np.sqrt(np.diag(C)*max(1,c)),c
out=[]
print('windows per run',G.groupby('run').size().to_dict(),'within 600 s of the true start',(G.tr<600).groupby(G.run).sum().to_dict())
for v in('w15','w40','p50'):
    for cut,rc,n16,pre in itertools.product((0,600,1200),(0,1),(0,1),(0,1)):
        g=G[G.tr>=cut]; y=g[v].values.astype(float); D=pd.get_dummies(g.run).values.astype(float)
        X=[D if rc else np.ones((len(g),1)),g[['A1.2117']].values]+([g[['A10.29']].values] if n16 else [])+([D*np.exp(-g.tr.values/194.5)[:,None]] if pre else [])+[g[['A194.5']].values]
        b,e,c=fit(y,np.hstack(X)); out.append(dict(rate=v,cut=cut,runconst=rc,n16=n16,prehist=pre,n=len(g),amp=b[-1],err=e[-1],chi2=c))
O=pd.DataFrame(out); O.to_csv('al28fit.csv',index=False); print(O.round(3).to_string())
g=G[G.tr>=600]; D=pd.get_dummies(g.run).values.astype(float); X=np.hstack([D,g[['A1.2117','A10.29']].values,D*np.exp(-g.tr.values/194.5)[:,None],g[['A194.5']].values])
for v in('w15','w40','p50'): print(v,{a:'%.2f+-%.2f'%tuple(x[-1] for x in fit(g[v+a].values.astype(float),X)[:2]) for a in 'ABCD'})
