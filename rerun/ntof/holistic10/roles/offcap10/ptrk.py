import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic10/offcap10'); import sim1,src,numpy as np,pandas as pd,ana
d,n=sim1.load([ana.R],False); P=src.points2('3he'); d['D']=np.sqrt(d.x**2+d.y**2+d.z**2); P['D']=np.sqrt(P.x**2+P.y**2+P.z**2); B=[0,200,300,400,600,1000,2000,5000,1e5]; d['wt']=d.w*d.trig
for nm,sel in(('notH',lambda q,z:q[z]!=1),('H',lambda q,z:q[z]==1)):
    a=d[sel(d,'Zs')]; b=P[sel(P,'Z')]; g=pd.DataFrame(dict(trk=a.groupby(['reg',pd.cut(a.D,B)],observed=True).wt.sum(),n=a.groupby(['reg',pd.cut(a.D,B)],observed=True).trig.sum(),cap=b.groupby(['reg',pd.cut(b.D,B)],observed=True).W.sum(),npt=b.groupby(['reg',pd.cut(b.D,B)],observed=True).size())); g['p']=g.trk/g.cap; print(nm); print(g.round(7).to_string())
