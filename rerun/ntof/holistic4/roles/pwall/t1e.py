"""t1e.py -- where does the time tail come from? dt(wall end - plastic) per run, channel, bunch, amplitude and time"""
import numpy as np,pandas as pd
d=pd.read_parquet('t1d_ev.parquet'); d=d[(d.E>=3)&(d.E<9)&(d.E>=d.Eo)]; L=[]
for g in range(4):
    x=d[(d[f't{g}0'].abs()<100)&(d[f't{g}1'].abs()<100)]; L.append(pd.DataFrame(dict(f=x.f,arm=x.arm,bar=x.bar,g=g,t=x.t,E=x.E,a=x[f't{g}0']+7,b=x[f't{g}1']+7,m=np.minimum(x[f'm{g}0'],x[f'm{g}1']))))
L=pd.concat(L); L['mean']=(L.a+L.b)/2; L['dif']=L.a-L.b
rob=lambda s:np.subtract(*np.percentile(s,[84,16]))/2
print('all',L['mean'].median(),rob(L['mean']),rob(L.dif)); print(np.histogram(L['mean'],np.arange(-60,81,10)))
z=L.groupby(['arm','bar','g'])['mean'].agg(['median',rob]); print(z.round(1).unstack(['bar']).to_string())
z=L.groupby(['f','arm'])['mean'].median().unstack(); print('run medians\n',z.round(1).T.to_string())
L['m0']=L['mean']-L.groupby(['f','arm','bar','g'])['mean'].transform('median'); print('width after run/bar/group median',rob(L.m0),'|m0|>12',(L.m0.abs()>12).mean())
for c,b in(('m',[0,10,20,30,40,60,400]),('E',[3,3.6,4.4,5.5,7,9]),('t',[45,50,55,60,70,78])): print(c,L.groupby(pd.cut(L[c],b)).m0.agg([rob,lambda s:(s.abs()>12).mean(),'size','median']).round(3).to_string())
print(L.groupby(['arm']).m0.agg([rob,lambda s:(s.abs()>12).mean(),lambda s:(s>12).mean()]))
