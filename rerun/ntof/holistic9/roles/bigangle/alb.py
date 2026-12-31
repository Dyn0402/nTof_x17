"""alb.py -- full, unskimmed-by-class runs (3.9e6 decays, two-arm events complete): origin and time of the second arm's track."""
import pandas as pd,numpy as np,os,sys,glob
os.chdir('/media/ucla/work/ntof_pass2/holistic4/pairs2'); sys.path.insert(0,'.'); import simlib as S
X='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'; bs=[X+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]+S.runs('b12_*')+sorted(f[:-6] for f in glob.glob('/media/ucla/work/ntof_pass2/holistic6/neigh/sim/n12_*_n.txt')); d,N=S.read(bs); T=[];A=[]
for i,b in enumerate(bs):
    t=pd.read_parquet(b+'_tracks.parquet'); t['id']=i*10**8+t.event; T.append(t[t.w_hi-t.w_lo>=20]); a=pd.read_parquet(b+'_arms.parquet',columns=['event','arm','t_wall']); a['id']=i*10**8+a.event; A.append(a)
T=pd.concat(T);A=pd.concat(A); x=d[d.tr&d.trk][['id','arm']]; w=d[d.wall][['id','arm']]; v=x.merge(w,on='id',suffixes=('1','2')); v=v[(v.arm1!=v.arm2)&~(v.arm1+v.arm2).isin([1,5])]
for i in '12': v=v.merge(A[['id','arm','t_wall']].rename(columns=dict(arm='arm'+i,t_wall='t'+i)),on=['id','arm'+i],how='left')
v['dt']=v.t2-v.t1; T['r']=np.hypot(T.ox,T.oz); s=T.sort_values('ke',ascending=False).drop_duplicates(['id','arm']).rename(columns=dict(arm='arm2')); v=v.merge(s[['id','arm2','track','parent','ke','ov','op','r','oy','tu','tv','gx','gy','gz','px','py','pz']],on=['id','arm2'],how='left'); f=T.sort_values('ke',ascending=False).drop_duplicates(['id','arm']).rename(columns=dict(arm='arm1',track='tk1')); v=v.merge(f[['id','arm1','tk1']],on=['id','arm1'],how='left')
v['trk']=v.ke.notna(); v['gate']=(v.tu.abs()<.5)&(v.tv.abs()<.5); v['late']=v.dt>1; v['same']=v.track==v.tk1; v['orig']=np.where(~v.trk,'no track',np.where(v.r<60,'capsule','elsewhere'))
print('decays',N,'wall pairs',len(v)); print(pd.crosstab([v.orig,v.same],[v.late,v.gate])); print('dt',np.histogram(v.dt,np.arange(-4.5,7.6,1))[0]); z=v[v.late|(v.orig=='elsewhere')|v.same]; print(z.groupby(['ov','op']).size().sort_values(ascending=False).head(10)); print('elsewhere/same/late: ke',np.nanpercentile(z.ke,[16,50,84]).round(2)); v.to_parquet('/media/ucla/work/ntof_pass2/holistic9/bigangle/alb.parquet')
