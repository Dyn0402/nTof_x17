"""r2 per trigger variant available from the lepton table (0.5/0.5 legs): own arm, other arm, any. |tan|<0.5, >=20 mm, w dir any."""
import pandas as pd,numpy as np,glob
P='/media/ucla/work/ntof_pass2/g4_sim/same_arm/out/'
import sys;sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
from sept26_prelim_analysis import same_chamber_g4 as G
L=pd.concat([pd.read_parquet(f,columns=['file','event','arm','track','parent','op','w_min','w_max','px0','py0','pz0','gx0','gy0','gz0','u0','v0','w0','ke0','wall_eV','plas_eV','trig_arms','cap','ox','oz','gamma_E']) for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/g4_sim/same_arm/parts/*.parquet'))],ignore_index=True)
L=L[(L.w_max-L.w_min)>=20]; O=[]
for a in range(4):
    R,t,_=G.frame(L,a); q=L[L.arm==a].copy(); d=np.c_[q.px0,q.py0,q.pz0]@R.T; q['tu']=d[:,0]/d[:,2]; q['tv']=d[:,1]/d[:,2]; q['um']=q.u0+q.tu*(35.1-q.w0); q['vm']=q.v0+q.tv*(35.1-q.w0); O.append(q)
L=pd.concat(O); L['fn']=L.file.str.extract(r'job(\d+)')[0].astype(int); L.drop(columns='file').to_parquet('lep20.parquet')
L=L[(L.tu.abs()<.5)&(L.tv.abs()<.5)]
e=L.groupby(['fn','event','arm']).agg(n=('arm','size'),trig=('trig_arms','first')).reset_index()
e['own']=(e.trig.to_numpy()>>e.arm.to_numpy())&1; e['oth']=(e.trig.to_numpy()&~(1<<e.arm.to_numpy()))>0
def r(m): k=(e[m].n>=2).sum(); N=m.sum(); return f'N1={N} r2(ev)={k/N*100:.2f}+-{np.sqrt(k)/N*100:.2f}%'
for l,m in (('all untriggered',e.trig>=0),('any',e.trig>0),('own',e.own==1),('own only',(e.own==1)&~e.oth),('other only',(e.own==0)&e.oth)):
    print(l,r(m),'| A',r(m&(e.arm==2)),'| C',r(m&(e.arm==3)))
print('own fraction of tracked triggered:',(e.own[e.trig>0]).groupby(e.arm).mean().to_dict())
