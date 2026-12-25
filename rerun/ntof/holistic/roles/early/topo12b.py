"""topo12b.py -- topo.csv shares after removal of 12B: late production events (30-79 ms) x carbon factor of the target (cfgsplit.csv) x exp factor -> topo_sub.csv"""
import os; from topo import *; import io,contextlib
F={'none':.154,'B4C':.314,'3He':.90,'Pb a':.72,'Pb b':.875,'3He prod':1.,'3He 19Jul':.9,'Marex':.45,'Marex2':.45}; ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14); s=ex(2,20)/ex(30,79); O=[]
P,H,Q,TE,AE=X['3He prod']; L={}
for a in range(4):
    q,e,w,m,_=trig(P,'3He prod',a,0); k=(q['t']>=30)&(q['t']<79); q,e,w,m=q[k],e[k],w[k],m[k]; n=k.sum(); L[ARM[a]]=dict(rate=n/Q.sum(),wtail=(w>WT16[ARM[a]]).mean(),two=(m>=2).mean(),cross=(((q['grp']==0)&(q['bar']==2))|((q['grp']==3)&(q['bar']==1))).mean(),hardE=(e>5.5).mean(),n=n)
print(pd.DataFrame(L).round(3).to_string())
for _,r in R.iterrows():
    l=L[r.arm]; b=l['rate']*s*F[r.cfg]; f=b/r.rate; o=dict(arm=r.arm,cfg=r.cfg,f12B=f,rate=r.rate-b,e_rate=r.e_rate)
    for v in('wtail','two','cross','hardE'): el=(l[v]*(1-l[v])/l['n'])**.5; o[v]=(r[v]-f*l[v])/(1-f); o['e_'+v]=np.hypot(r['e_'+v],f*el)/(1-f)
    O.append(o)
T=pd.DataFrame(O).sort_values(['arm','cfg']); T.to_csv(D+'topo_sub.csv',index=False); print(T.round(3).to_string())
W=T.copy()
for c,g_ in T.groupby('cfg'):
    print(c,{v:(round((g_[v]/g_['e_'+v]**2).sum()/(1/g_['e_'+v]**2).sum(),3),round((1/g_['e_'+v]**2).sum()**-.5,3)) for v in('wtail','two','cross')})
