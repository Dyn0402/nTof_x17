"""s3.py -- wall pulse of the second arm: data (all in-time second tracks in the gate, any vertex) against Geant4 (r2 and full), shape and absolute per trigger."""
import pandas as pd,numpy as np,os,sys
d=pd.read_parquet('in.parquet'); d=d[~d.pair.isin(['AC','BD'])&d.good&d.tok&(d.arm2!='B')&(d.arm1!='B')].sort_values('mv2',ascending=False).drop_duplicates(['f','pid']); d=d[~((d.miss2<40)&(d.gt2.abs()>1.2))&~((d.miss1<40)&(d.gt1.abs()>1.2))]
j=pd.read_parquet('j_r2.parquet'); print([c for c in j if 'w' in c.lower() or 'mv' in c.lower()][:20])
sys.path.insert(0,'../../holistic4/pairs2'); os.chdir('../../holistic4/pairs2'); import simlib as S, scint_cal_snap as SC, glob
O=[]
for b in sorted(f[:-6] for f in glob.glob('/media/ucla/work/ntof_pass2/holistic6/neigh/sim/r2_*_n.txt')):
    A=pd.read_parquet(b+'_arms.parquet'); t=pd.read_parquet(b+'_tracks.parquet'); t=t[(t.w_hi-t.w_lo>=20)&(t.tu.abs()<.5)&(t.tv.abs()<.5)].sort_values('ke',ascending=False).drop_duplicates(['event','arm']); a=[]
    for q in range(4): z=A[A.arm==q]; tr,p,w=SC.triggers(z[['pL','pR']].to_numpy(float),z[['g0','g1','g2','g3']].to_numpy(float),S.L[q],np.random.default_rng(q),period='prod'); a.append(pd.DataFrame(dict(event=z.event.to_numpy(),arm=q,tr=np.asarray(tr),mv=np.asarray(w).max(1),wE=z.wall_max.to_numpy())))
    a=pd.concat(a).merge(t[['event','arm','ke']],on=['event','arm']); m=a[a.tr].merge(a,on='event',suffixes=('1','2')); m=m[(m.arm1!=m.arm2)&~(m.arm1+m.arm2).isin([1,5])&(m.arm1!=1)&(m.arm2!=1)]; O.append(m)
m=pd.concat(O); B=[0,4,8,12,18,25,35,50,70,100,150,1e9]; print('mV',B); print('sim ',np.histogram(m.mv2,B)[0]); print('data',np.histogram(d.mv2,B)[0]); h=np.histogram(m.mv2[m.mv2>12],B)[0]; print('sim scaled to data >50 mV',(h*(d.mv2>50).sum()/(m.mv2>50).sum()).round(0))
for lo,hi in ((0,60),(60,150),(150,1e9)): z=d[(d.vax>=lo)&(d.vax<hi)]; print(lo,hi,np.histogram(z.mv2,B)[0])
