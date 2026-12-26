"""perf.py -- B by velocity class on the held-out half: track fraction, share pointing to the capsule, width, charge; A, C references; tracks and pairs recovered -> perf.csv"""
import numpy as np,pandas as pd; from v0 import fit
from gas import *; wB=water(33.2/R,700/GAP); CX,CY=1.056,1.045
EDG=[0,3,5,8,14,24,40]; NAME=['V: < 3','V: 3-5','IV: 5-8','III: 8-14','II: 14-24','I: > 24']
O=pd.read_parquet('cache/state.parquet',columns=['run','sub','bunch','v','v_sd','age','since']); O['sub']=O['sub'].astype(str)
b=pd.read_parquet('cache/bs.parquet'); b['tx']=b.x_w*1000/b.v/CX; b['ty']=-b.y_w*1000/b.v/CY; b['miss']=(b.x_local-14-239.1*b.tx)/np.hypot(1,b.tx); b['c']=pd.cut(b.v,EDG,labels=False)
E=pd.read_parquet('cache/ev.parquet'); E=E[E.coinc_B]; E['sub']=E['sub'].astype(str); E=E.merge(O[['run','sub','bunch','v']],on=['run','sub','bunch'],how='inner'); E['c']=pd.cut(E.v,EDG,labels=False); s=E['sub'].str[-4:].astype(int); E['test']=(E.run%2==1)|(s%2==1)
b['pt']=(b.miss.abs()<40); hp=b[b.pt][['tag','ev']].drop_duplicates(); hp['p']=True; E['tag']=E.tag.astype(str); E=E.merge(hp,on=['tag','ev'],how='left'); E['p']=E.p.fillna(False).astype(bool)
r=[]
for c in range(6):
    for nm,(lo,hi) in dict(mid=(12,25),late=(25,76)).items():
        e=E[(E.c==c)&E.test&(E.ms>=lo)&(E.ms<hi)]; g=b[(b.c==c)&b.test&(b.ms>=lo)&(b.ms<hi)&b.coinc_B]; q=g[g.wall_B&(g.x_local.abs()<130)&(g.y_local.abs()<130)]; X=(q.x_local.to_numpy(float)-14)/239.1; Y=(q.y_local.to_numpy(float)+29)/239.1
        f=fit(X,q.tx.to_numpy(float)); h=fit(Y,q.ty.to_numpy(float)); n=len(e); a=e.has.mean(); p=e.p.mean()
        r.append(dict(cls=NAME[c],time=nm,trig=n,frac=a,e_frac=(a*(1-a)/n)**.5,frac_point=p,point40=(g.miss.abs()<40).mean(),far60=(g.miss.abs()>60).mean(),slope_x=f[0]/.958,e_x=f[3]/.958,slope_y=h[0]/.816,e_y=h[3]/.816,core_x=f[2],core_y=h[2],charge=(q.x_q_sum+q.y_q_sum).median(),wall=g.wall_B.mean(),bias_x0=f[1]))
Rr=pd.DataFrame(r); Rr.to_csv('perf.csv',index=False); pd.set_option('display.width',250); print(Rr.round(3).to_string())
for a,w in (('A',5),('C',28)):
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=['ms','x_local','y_local','tanx','tany',f'wall_{a}',f'coinc_{a}','x_q_sum','y_q_sum'],filters=[('ms','>=',12),('run','>=',84)]); d=d[d[f'coinc_{a}']]
    for nm,lo,hi in (('mid',12,25),('late',25,76)): g=d[(d.ms>=lo)&(d.ms<hi)]; m=(g.x_local-w-239.3*g.tanx)/np.hypot(1,g.tanx); print(a,nm,'point40',round((m.abs()<40).mean(),3),'far60',round((m.abs()>60).mean(),3),'charge',(g.x_q_sum+g.y_q_sum).median())
print('live time share by class',(O.groupby(pd.cut(O.v,EDG,labels=NAME),observed=True).size()/len(O)).round(3).to_dict())
b.to_parquet('cache/bc.parquet')
print('all runs: gated tracks ms>=12, coinc_B',b[(b.ms>=12)&b.coinc_B].groupby('c').size().to_dict(),' late>=25',b[(b.ms>=25)&b.coinc_B].groupby('c').size().to_dict())
