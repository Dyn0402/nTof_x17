import pandas as pd,numpy as np
r=pd.read_parquet('rest3.parquet'); f=(r.doca>40)|(r.vax>100); n=(r.doca<20)&(r.vax<60)
C=['q_rel','q_total','chi2dof_x','chi2dof_y','x_n_strips','y_n_strips','x_n_candidates','y_n_candidates','drift_len_mm','x_dchi2','y_dchi2']
for l2 in 'ACD':
    t={}
    for nm,k in (('near',n),('far prompt',f&(r.dl<.5)),('far .5-1.5',f&r.dl.between(.5,1.5)),('far late',f&(r.dl>1.5))):
        z=r[k&(r.arm2==l2)]; t[nm]=[len(z)]+[z[c+'2'].astype(float).median() for c in C]+[z.mv2.median(),z.mv1.median(),z.pl1.median(),z.pl2.gt(30).mean(),z.c1.abs().gt(45).mean(),z[C[2]+'1'].astype(float).median(),z.q_rel1.astype(float).median()]
    print(l2); print(pd.DataFrame(t,index=['n']+C+['mv2','mv1','pl1','pl2>30','|c1|>45','chi2x_1','q1']).round(2).T.to_string())
j=pd.read_parquet('cx.parquet'); q=j[j.m1<.5]
AX=np.array([-.082,1,.097]); CAP=np.array([-12.2,-35,-5.7])
P=q[['gx1','gy1','gz1']].to_numpy()-CAP; D=q[['px1','py1','pz1']].to_numpy(); nn=np.cross(D,AX); c=np.abs((P*nn).sum(1)/np.linalg.norm(nn,axis=1)); print('reservoir |c1|>45:',{str(b):round(float(np.average(c[(q.m2>b[0])&(q.m2<b[1])]>45,weights=q.n[(q.m2>b[0])&(q.m2<b[1])])),2) for b in ((0,.5),(.5,1.5),(1.5,50))})
