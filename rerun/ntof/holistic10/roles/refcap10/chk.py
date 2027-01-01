import pandas as pd,numpy as np
p=pd.read_csv('/media/ucla/work/ntof_pass2/holistic4/captrk/peak.csv'); q=p[(p.lo>=3)&(p.hi<=16)]; print(q.groupby(['arm','cls'])[['caps','pred','total']].sum())
q=pd.read_csv('/media/ucla/work/ntof_pass2/holistic4/captrk/peak_e1.03.csv'); q=q[(q.lo>=3)&(q.hi<=16)]; print(q.groupby(['arm','cls'])[['caps','pred']].sum())
s=pd.read_parquet('../offcap10/simtracks.parquet'); k=s[s.t.between(3,16)&(s.arm>1)&s.cap]; print('offcap10 capsule part, with REC',k.groupby(['arm','off']).wt.sum().round(3).to_dict())
b=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic4/captrk/simb12.parquet')
import sys; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17']; from sept26_prelim_analysis import capsule_b12 as Bc
c=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic4/captrk/simtrk.parquet')
import os; os.chdir('/media/ucla/work/ntof_pass2/holistic4/captrk')
for nm,f in(('12B',b),('capture',c)):
    for i,a in((2,'A'),(3,'C')):
        e=f[f.arm==i].sort_values('own_p',ascending=False).drop_duplicates(['job','seed','event']); r=Bc.resid(a); r=r.iloc[np.random.default_rng(1).integers(0,len(r),len(e))]; x=e.um.to_numpy()+r.du.to_numpy(); tx=e.tu.to_numpy()+r.dtu.to_numpy(); y=e.vm.to_numpy()+r.dv.to_numpy(); ty=e.tv.to_numpy()+r.dtv.to_numpy(); px=x-239.6*tx; px-=np.median(px); ok=(abs(tx)<.5)&(abs(ty)<.5)&(abs(x)<200)&(abs(y)<200); print(nm,a,len(e),'off/on %.4f'%((ok&(abs(px)>40)).sum()/(ok&(abs(px)<=40)).sum()))
