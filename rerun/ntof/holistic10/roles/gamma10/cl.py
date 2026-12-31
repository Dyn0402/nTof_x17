import numpy as np,pandas as pd; from ana import *; from src import points,SET,C
from ntof_calorimetry import scint_cal as sc
def room(f,per):
    r=np.random.default_rng(3); x=np.load(C+f+'.npz'); t=x['t']/1e6; win=(t>1.008)&(t<20)&(x['kind']!=3); O=[]
    for a in range(4):
        for b in(0,1):
            q=np.flatnonzero(win&(x['arm']==a)&(x['p'][:,b]>.5)); e=x['p'][q,b].astype(float); n=G[a]+str(b+1)
            for _ in range(NR): E=sc.plastic_MeV(sc.smear_mV(e,n,r,period=per),n,period=per)[0]; k=(E>3)&(E<7); O.append(pd.DataFrame(dict(id=q[k],p2=q[k],w=x['w'][q][k]/NR,Z=x['Z'][q][k],reg=x['reg'][q][k],kind=x['kind'][q][k])))
    return pd.concat(O)
for tg in('3he','none'):
    A=room(SET[tg][1],PER[tg]); d,_=load(tg,'G'); h=d[d.hard]; P,c,n=points(tg)
    T=pd.concat(dict(room=tab(A,['reg','Z']),G=tab(h,['reg','Z'])),axis=1); T['cap']=c; T['npt']=n; print(tg,A.w.sum(),h.w.sum(),A.groupby('kind').w.sum().to_dict()); print(T.sort_values(('room','v'),ascending=False).head(28).round(2).to_string()); print(pd.concat(dict(room=tab(A,['reg']),G=tab(h,['reg'])),axis=1).round(1).to_string())
