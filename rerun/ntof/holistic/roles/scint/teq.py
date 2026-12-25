"""Equivalent sharp edge T_eq: the threshold that lets the same number of candidates through as the measured turn-on,  N(x > T_eq) P = N_fired  (x < 1.8 edge), P = plateau from 1.35-1.8 edge.
x50, x10, x90: crossings of the binned turn-on (1.5 % bins, isotonic). Errors from 200 bootstraps. t > 12 ms unless said. -> edges.csv edges_run.csv edges_time.csv edges_ppp.csv"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np
from edge2 import *
X0={('plastic',0):118,('plastic',1):140,('plastic',2):157,('plastic',3):135,('wall',0):27,('wall',1):36,('wall',2):38,('wall',3):40}
rng=np.random.default_rng(1)
def iso(y,w):
    y=list(y);w=list(w);n=[1]*len(y);i=0;Y=[];W=[];N=[]
    for a,b in zip(y,w):
        Y.append(a);W.append(b);N.append(1)
        while len(Y)>1 and Y[-2]>Y[-1]:
            s=W[-2]+W[-1]; v=(Y[-2]*W[-2]+Y[-1]*W[-1])/s if s else 0; c=N[-2]+N[-1]; Y=Y[:-2]+[v];W=W[:-2]+[s];N=N[:-2]+[c]
    return np.repeat(Y,N)
def one(x,f):
    pl=(x>1.35)&(x<1.8); P=f[pl].mean(); k=(x>.6)&(x<1.8); xs=np.sort(x[k])[::-1]; n=(f[k].sum()-.003*(k.sum()))/P; i=int(np.clip(round(n),1,len(xs)-1)); T=.5*(xs[i-1]+xs[i])
    e=np.arange(.7,1.8,.02); w=np.histogram(x,e)[0]; h=np.histogram(x[f],e)[0]; y=iso(np.where(w>0,h/np.maximum(w,1),0),w+1e-6)/P; c=.5*(e[1:]+e[:-1]); return [T]+[np.interp(q,y+np.arange(len(y))*1e-9,c) for q in(.5,.1,.9)]+[P]
def teq(d,x0,nb=60):
    x=d.x.to_numpy()/x0; f=d.f.to_numpy(); near=int(((x>.9)&(x<1.2)).sum())
    if near<25 or ((x>1.35)&(x<1.8)).sum()<30: return dict(near=near)
    v=one(x,f); B=np.array([one(x[i],f[i]) for i in rng.integers(0,len(x),(nb,len(x)))]); e=B.std(0)
    return dict(T_eq=v[0]*x0,T_err=e[0]*x0,x50=v[1]*x0,x50_err=e[1]*x0,x10=v[2]*x0,x90=v[3]*x0,P=v[4],P_err=e[4],near=near)
def table(C,by,name,nb=60):
    R=[]
    for a,k,c in CH:
        d,_=sel(C,a,k,c); x0=X0[(k,a)]
        for v,q in ([('all',d)] if by is None else d.groupby(by(d),observed=True)): R.append(dict(arm='ABCD'[a],kind=k,ch=c,slice=str(v),**teq(q,x0,nb)))
    R=pd.DataFrame(R); R.to_csv(name,index=False); return R
if __name__=='__main__':
    C=load(); C.to_parquet('live_cand.parquet'); L=C[C.t>12]; print(len(C),sorted(C.run.unique().tolist())); pd.set_option('display.width',250)
    print(table(L,None,'edges.csv',200).round(2).to_string())
    print(table(C,lambda d:pd.cut(d.t,[1.2,3,6,12,20,35,74]),'edges_time.csv').pivot(index=['arm','kind','ch'],columns='slice',values=['T_eq','T_err']).round(1).to_string())
    print(table(C[C.t<8],lambda d:np.where(d.ppp>600,'ded','par'),'edges_ppp.csv').pivot(index=['arm','kind','ch'],columns='slice',values=['T_eq','T_err']).round(1).to_string())
    r=table(L,lambda d:d.run,'edges_run.csv',30); print(r[r.kind=='plastic'].pivot(index='slice',columns=['arm','kind','ch'],values='T_eq').round(1).to_string()); print(table(L,lambda d:pd.cut(d.run,[0,82,105,120,134,144,170]),'edges_epoch.csv',30).pivot(index=['arm','kind','ch'],columns='slice',values=['T_eq','T_err']).round(1).to_string())
