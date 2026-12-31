import glob,numpy as np,pandas as pd,sys,os
C=['event_id','arm','trig_arm','t_since_flash_ns','gated','point_like','corner_fake','low_charge','d_early','angle_calibrated','dca_axis_mm','coinc_A','coinc_B','coinc_C','coinc_D','wall_A','wall_B','wall_C','wall_D','n_wall_arms']
b=lambda s:s.astype('boolean').fillna(False).to_numpy(bool); O=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/stage3_r5/tracks_run_*.parquet'))[::3]:
    if int(f.split('run_')[-1].split('_')[0])<84: continue
    d=pd.read_parquet(f,columns=C); ms=d.t_since_flash_ns.to_numpy(float)/1e6; k=(ms>=26)&(ms<76)&(d.arm.map(dict(A=0,B=1,C=2,D=3)).to_numpy()==d.trig_arm.fillna(-1).to_numpy())&b(d.gated)&~b(d.point_like)&~b(d.corner_fake)&~b(d.low_charge)&~b(d.d_early); d=d[k&(d.dca_axis_mm.to_numpy(float)<45)].drop_duplicates('event_id'); q=pd.DataFrame({'arm':d.arm.to_numpy()}|{c:b(d[c]) for c in C[11:19]}); O.append(q)
q=pd.concat(O); print('data share'); print(q.groupby('arm').agg(['mean']).round(4).to_string()); print(q.groupby('arm').size().to_dict())
os.chdir('/media/ucla/work/ntof_pass2/holistic4/pairs2'); sys.path.insert(0,'.'); import simlib as S
N6='/media/ucla/work/ntof_pass2/holistic6/neigh/sim/'; bs=S.runs('b12_*')+sorted(f[:-6] for f in glob.glob(N6+'n12_*_n.txt'))+['/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]
d,N=S.read(bs); t=d[d.tr&d.trk][['id','arm']]; w=d[d.wall][['id','arm']]; j=t.merge(w,on='id',suffixes=('','2')); L=np.array(list('DBAC')); print('sim',N,len(t)); print((pd.crosstab(L[j.arm],L[j.arm2]).div(pd.Series(L[t.arm]).value_counts(),axis=0)).round(4).to_string())
