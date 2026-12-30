"""same.py -- second tracks in the SAME chamber per tracked own trigger: 12B in the capsule against 12B in the counters (outside births). Two e tracks > 20 mm of the gap, |tan| < .5, more than 24 mm apart at the gap entry."""
import os,sys; h=os.getcwd(); sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/pairs2'); os.chdir('/media/ucla/work/ntof_pass2/holistic4/pairs2'); sys.argv=['x']; import simlib as S,pandas as pd,numpy as np; os.chdir(h); X='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'
FL=dict(plastic=85985,wall=38871,liquid=139281,lsvessel=53675); CW=dict(plastic=1.,wall=.25/.452,liquid=2.164/1.62,lsvessel=.827/.624); R=[]
for k in ('B2_1','plastic_1','wall_1','liquid_1','lsvessel_1'):
    d,N=S.read([X+k]); t=pd.read_parquet(X+k+'_tracks.parquet',columns=['event','arm','track','gx','gy','gz','w_lo','w_hi','tu','tv']); t=t[(t.w_hi-t.w_lo>=20)&(t.tu.abs()<.5)&(t.tv.abs()<.5)]
    j=t.merge(t,on=['event','arm'],suffixes=('','2')); j=j[(j.track<j.track2)&(np.sqrt((j.gx-j.gx2)**2+(j.gy-j.gy2)**2+(j.gz-j.gz2)**2)>24)]; p=j.drop_duplicates(['event','arm'])[['event','arm']].assign(two=1); o=d[d.tr&d.trk].merge(p,on=['event','arm'],how='left')
    for a in (2,3): q=o[o.arm==a]; c=k[:-2]; R.append(dict(src=k,arm=S.L[a],n=len(q),two=int(q.two.fillna(0).sum()),per1e5=q.two.fillna(0).mean()*1e5,wt=0 if k=='B2_1' else len(q)/N*CW[c]*FL[c]))
R=pd.DataFrame(R); print(R.round(1).to_string())
for a,s in (('A',.956),('C',.941)): q=R[R.arm==a]; c=q.per1e5.iloc[0]; o=q[1:]; m=np.average(o.per1e5,weights=o.wt); print(a,'capsule %.0f, outside %.0f, mixture at capsule share %.3f: factor %.3f on the expectation'%(c,m,s,s+(1-s)*m/c))
