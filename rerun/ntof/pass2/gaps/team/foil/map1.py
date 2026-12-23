"""map1.py -- T(x,y) in cells for A,C,D, both views, with bootstrap errors; also 1-D profiles in x and y. Output map1.csv, prof1.csv"""
import sys; from fl import *; import pandas as pd
rng=np.random.default_rng(1); rows=[];P=[]
arm=sys.argv[1]; G=fitter(arm); E=np.linspace(-200,200,9)
for p in 'xy':
    d=load(arm,p); n=len(d['u']); S=d['S']
    if n>60000: i=rng.choice(n,60000,False); d={k:v[i] for k,v in d.items()}; S=d['S']
    vr=d['vf']/d['vf'].mean()
    a,b=np.digitize(d['u'],E)-1,np.digitize(d['v'],E)-1
    def one(i,B=12):
        T=G.fit(med(S[i])); w=hw(med(S[i])); e=np.std([G.fit(med(S[rng.choice(i,len(i))]))[1] for _ in range(B)])
        return dict(n=len(i),t0=T[0],T=T[1],Te=e,hw=w[1],tl=w[0],b=T[3]/T[2],vrel=vr[i].mean(),nsig=d['nsig'][i].mean(),q=np.median(d['q'][i]),tan=np.median(abs(d['tan_pass'][i])))
    for i in range(8):
        for j in range(8):
            k=np.flatnonzero((a==i)&(b==j))
            if len(k)>=60: rows.append(dict(arm=arm,view=p,u=(E[i]+E[i+1])/2,v=(E[j]+E[j+1])/2,**one(k)))
    F=np.linspace(-200,200,17)
    for ax in 'uv':
        c=np.digitize(d[ax],F)-1
        for i in range(16):
            k=np.flatnonzero(c==i)
            if len(k)>=60: P.append(dict(arm=arm,view=p,ax=ax,at=(F[i]+F[i+1])/2,**one(k)))
R=pd.DataFrame(rows);P=pd.DataFrame(P); R.to_csv(H/f'map1_{arm}.csv',index=False);P.to_csv(H/f'prof1_{arm}.csv',index=False)
for p in 'xy':
    m=R[R.view==p]; print(arm,p,'T x vrel, rows y down from top, cols x'); print((m['T']*m.vrel).groupby([m.v,m.u]).mean().unstack().iloc[::-1].round(0).to_string()); print('err med',m.Te.median(),' n med',m.n.median())
    print(P[P.view==p].drop(columns=['arm','view']).round(2).to_string(index=False))
