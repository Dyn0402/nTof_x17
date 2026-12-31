"""dirs.py -- few direction numbers of the off-capsule tracks, 4-14 ms (Geant4 3-16 ms), data and every Geant4 source group: C / A, share going up, share with slope > 0 in x, share near the edge of the chamber, share that points below / above the capsule at its plane -> dirs.csv"""
import numpy as np,pandas as pd; ME='/media/ucla/work/ntof_pass2/holistic10/offcap10/'; S=pd.read_parquet(ME+'simtracks.parquet'); S=S[(S.arm>1)&S.off&S.t.between(3,16)]; q=pd.read_parquet(ME+'sample.parquet',filters=[('late','=',0)]); q=q[q.off]; T=pd.read_csv(ME+'table1.csv'); T=T[(T.lo==3)&(T.hi==16)].set_index('arm')
def num(x,y,tx,ty,w,pt=None):
    F=dict(up=ty>0,right=tx>0,edge_x=abs(x)>160,upper=y>0,steep_y=abs(ty)>.3,steep_x=abs(tx)>.3,below=(y-239.6*ty)<-100,above=(y-239.6*ty)>40); r={}
    for k,m in F.items():
        p=w[m].sum()/w.sum(); r[k]=p; r['e_'+k]=np.sqrt(((w*(m-p))**2).sum())/abs(w.sum())
    return r
O=[]
for a,i in(('A',2),('C',3)):
    d=q[q.arm==a]; O.append(dict(arm=a,src='data',rate=T.off[a],**num(*[d[c].to_numpy(float) for c in('x_local','y_local','tanx','tany','W')]))); s=S[S.arm==i]
    for g,k in[('Geant4, all',s)]+list(s.groupby('grp')):
        if k.trig.sum()>5: O.append(dict(arm=a,src=g,rate=k.wt.sum(),n=k.trig.sum(),**num(*[k[c].to_numpy(float) for c in('X','Y','TX','TY','wt')])))
O=pd.DataFrame(O); O.to_csv(ME+'dirs.csv',index=False)
f=lambda r,c:'%.2f+-%.2f'%(r[c],r['e_'+c]); C=[c for c in O.columns if 'e_'+c in O.columns and c[:2]!='e_']; print(pd.DataFrame([dict(arm=r.arm,src=r.src,rate=round(r.rate,2),n=r.get('n'),**{c:f(r,c) for c in C}) for _,r in O.iterrows()]).to_string())
