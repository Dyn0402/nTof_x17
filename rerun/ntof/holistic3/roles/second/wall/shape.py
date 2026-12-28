"""shape.py -- pairs, plastic 3-7 MeV: wall MeV spectrum, group x bar, number of groups; data 3He production early (4 time windows) and late, Geant4 room, 12B"""
import numpy as np,pandas as pd,sys
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import scint_cal as SC
WB=np.array([.3,.45,.6,.75,.9,1.1,1.4,1.8,2.4,20]); ED=np.array([[SC.wall_MeV(SC.edge(f'W{a}{g+1}'),f'{a}{g+1}')[0] for g in range(4)] for a in 'ABCD']); rng=np.random.default_rng(4)
d=pd.read_parquet('wall/wds.parquet'); d=d[(d.E>=3)&(d.E<7)&(d.E>=d.Eo)]; dl=d[d.t>=45]
def show(l,E,wE,grp,bar,ng,w,n0):
    s=w.sum(); print(f'{l:14s} P {s/n0:.3f}  wall MeV',(np.histogram(wE,WB,weights=w)[0]/s).round(3),'  ng>=2 %.3f'%(w[ng>=2].sum()/s),' group x bar1',np.array([w[(grp==g)&(bar==1)].sum()/s for g in range(4)]).round(3),'bar2',np.array([w[(grp==g)&(bar==2)].sum()/s for g in range(4)]).round(3),'crossed %.3f'%((w[(grp==0)&(bar==2)].sum()+w[(grp==3)&(bar==1)].sum())/s))
print('wall bins',WB)
def mc(l,D,E,bar,arm,g,w,arr):
    for a in arr: pass
    G=np.stack([SC.wall_MeV(SC.smear_wall_mV(g[:,j],'A1',rng),'A1')[0] for j in range(4)],1); m=G>ED[arm]; x=np.where(m,G,0); h=m.any(1)
    show(l,E[h],x.max(1)[h],x.argmax(1)[h],bar[h],m.sum(1)[h],w[h],w.sum())
for arr,nm in((range(4),'all'),((0,2),'A+C')):
    print('arms',nm); q=d[d.arm.isin(arr)]
    for a,b in((1.2,2),(2,4),(4,8),(8,16),(45,78)):
        z=q[(q.t>=a)&(q.t<b)]; h=z[z.hit]; show(f'data {a}-{b}',h.E,h.wE.to_numpy(),h.grp.to_numpy(),h.bar.to_numpy(),h.ngrp.to_numpy(),np.ones(len(h)),len(z))
    c=pd.read_parquet('wall/clu2.parquet'); M=np.array([3,1,0,2]); c['A']=M[c.arm]; c=c[c.A.isin(arr)]; c['bar']=np.where(c.p0>=c.p1,1,2)
    for s in('he','w20','b4','jn'): x=c[(c.cfg==s)&(c.E>=3)&(c.E<7)]; mc('G4 '+s,None,x.E.to_numpy(),x.bar.to_numpy(),x.A.to_numpy(),x[['g0','g1','g2','g3']].to_numpy(),x.w.to_numpy(),arr)
    x=c[c.cfg.isin(['he','w20'])&(c.E>=3)&(c.E<7)&(np.sqrt(c.x**2+c.y**2+c.z**2)<80)]; mc('G4 <8 cm',None,x.E.to_numpy(),x.bar.to_numpy(),x.A.to_numpy(),x[['g0','g1','g2','g3']].to_numpy(),x.w.to_numpy(),arr)
    for t in('c0','pl0','cham0','ves0'):
        x=pd.read_parquet(f'wall/sim/{t}_arms.parquet'); x['A']=M[x.arm]; x=x[x.A.isin(arr)]; p=x[['pL','pR']].to_numpy(); E=p.max(1); k=(E>=3)&(E<7); mc('12B '+t,None,E[k],p.argmax(1)[k]+1,x.A.to_numpy()[k],x[['g0','g1','g2','g3']].to_numpy()[k],np.ones(k.sum()),arr)
