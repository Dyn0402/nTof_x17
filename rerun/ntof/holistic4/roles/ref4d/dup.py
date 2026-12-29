import os; os.chdir('/media/ucla/work/ntof_pass2/holistic4/pairs2')
from simlib import *
import pyarrow.parquet as pq
print(pq.read_schema('sim/al_1_tracks.parquet').names)
def full(bases,seed):
    d,N=read(bases,seed=seed); T=[]
    for i,b in enumerate(bases):
        t=pd.read_parquet(b+'_tracks.parquet'); t['id']=i*10**8+t.event; T.append(t[['id','arm','track','parent','ov','op','ox','oy','oz','t','ke']].rename(columns=dict(track='tk',ke='k2')))
    T=pd.concat(T); d['tk']=d.track; return d,N,T
X3='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'
S={'al4':(runs('al_*'),3),'alAC':(sorted(f[:-6] for f in glob.glob('/media/ucla/work/ntof_pass2/holistic4/captrk/sim2/al_*_n.txt')),8),'b12':([X3+k for k in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]+runs('b12_*'),1),'x17t':(runs('x17t_*'),7)}
for k,(b,sd) in S.items():
    d,N,T=full(b,sd); j=twoarm(d)
    for i in '12': j=j.merge(T.rename(columns={c:c+'_'+i for c in ('tk','parent','ov','op','ox','oy','oz','t','k2')}|{'arm':'arm'+i}),left_on=['id','arm'+i,'track'+i],right_on=['id','arm'+i,'tk_'+i],how='left')
    opp=((j.arm1+j.arm2==5)|(j.arm1+j.arm2==1)); j['same']=j.track1==j.track2; m=smear(j,'cos',0.,rep=20); j['fs']=np.bincount(m.k,m.sig&(m.open>100),len(j))/20; j['reg']=np.bincount(m.k,m.sig&(m.open>129.1)&(m.open<=164.5),len(j))/20; j['sb']=np.bincount(m.k,m.sb&(m.open>150),len(j))/20
    print(k,'N %.3g files %d'%(N,len(b))); print(j.groupby([opp,'same']).agg(n=('id','size'),ev=('id','nunique'),sig=('fs','sum'),reg=('reg','sum'),sb=('sb','sum'),h=('h','sum')).round(2))
    if k!='x17t': print(j[opp][['arm1','arm2','track1','track2','same','ke1','ke2','parent_1','parent_2','ov_1','op_1','ov_2','op_2','fs','reg','sb','h']].round(2).to_string())
