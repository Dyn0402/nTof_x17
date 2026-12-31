"""build.py [part npart] -- own rebuild from stage3_r5 + wall lists: trigger arm X with a good track, any track in another arm Y (good or not) -> part_<i>.parquet. Own geometry, own wall clusters (12 ns, >12 mV)."""
import glob,sys,numpy as np,pandas as pd,pyarrow.parquet as pq
V='/media/ucla/work/ntof_pass2/stage3_r5/'; H='/media/ucla/work/ntof_pass2/holistic4/pairs2/cache/hits/'; i0,n0=int(sys.argv[1]),int(sys.argv[2])
F=['event_id','tag','arm','track_id','t_since_flash_ns','trig_arm']; FL=['gated','point_like','corner_fake','low_charge','d_early','angle_calibrated','x_slope_reliable','y_slope_reliable','tan_sane','x_quality_ok','y_quality_ok','xy_time_ok','xy_balance_ok','d_hole','censored_window']
T=['p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','y_local','tanx','tany','b_tanx','b_tany','b_quality','t_arr_ns','t_arr_err_ns','q_rel','q_total','x_n_strips','y_n_strips','x_w','y_w','chi2dof_x','chi2dof_y','x_tan_err','y_tan_err','x_dchi2','y_dchi2','x_n_candidates','y_n_candidates','drift_len_mm','x_f','y_f','x_t0','y_t0','x_q_u50','x_q_u90']
bb=lambda s:s.astype('boolean').fillna(False).to_numpy(bool); O=[]; N=[]
for f in [f for f in sorted(glob.glob(V+'tracks_run_*.parquet')) if int(f.split('run_')[-1].split('_')[0])>=84][i0::n0]:
    n=f.split('tracks_')[-1][:-8]; hv=set(pq.read_schema(f).names); d=pd.read_parquet(f,columns=[c for c in F+FL+T if c in hv]).reindex(columns=F+FL+T)
    ms=d.t_since_flash_ns.to_numpy(float)/1e6
    if len(d)==0 or (~np.isfinite(ms)).mean()>.999: continue
    d['ms']=ms; d=d[(ms>=8)&(ms<76)].copy()
    for c in FL: d[c]=bb(d[c])
    d['good']=d.gated&~d.point_like&~d.corner_fake&~d.low_charge&~d.d_early&(d.angle_calibrated|(d.arm=='B')); d['trg']=d.trig_arm.fillna(-1).astype(int).map(dict(enumerate('ABCD'))).fillna('-')
    B=(d.arm=='B').to_numpy(); 
    if (B&d.good).sum()>3: s=np.sign(np.polyfit(d.x_local[B&d.good],d.p0_z[B&d.good],1)[0]); d.loc[B,['d_x','d_y','d_z']]=np.c_[-np.ones(B.sum()),d.b_tany[B],s*d.b_tanx[B]]
    d=d[np.isfinite(d.d_x.astype(float))&np.isfinite(d.d_z.astype(float))]
    D=d[['d_x','d_y','d_z']].to_numpy(float); P=d[['p0_x','p0_y','p0_z']].to_numpy(float); D/=np.linalg.norm(D,axis=1)[:,None]; D*=np.where(P[:,0]*D[:,0]+P[:,2]*D[:,2]<0,-1,1)[:,None]; d[['d_x','d_y','d_z']]=D
    k=['event_id','tag']; a=d[d.good&(d.trg==d.arm)]; N.append(a.drop_duplicates(k)[['arm','ms']]); 
    j=a[k+['ms','arm','track_id']+T].merge(d[k+['arm','track_id','good','trig_arm']+FL+T],on=k,suffixes=('1','2')); j=j[j.arm1!=j.arm2].reset_index(drop=True); j['pid']=np.arange(len(j)); j['f']=n
    try: h=pd.read_parquet(H+n+'.parquet')
    except FileNotFoundError: print('no hits',n,len(j)); continue
    w=h[h.det<4].copy(); w['g']=(w.dn-1)//2; w=w.sort_values(['event_id','det','g','y']); w['c']=((w.y.diff()>12)|(w.event_id.diff()!=0)|(w.det.diff()!=0)|(w.g.diff()!=0)).cumsum(); w['yw']=w.y*w.mv; w['r']=w.dn%2
    c=w.groupby('c').agg(event_id=('event_id','first'),det=('det','first'),g=('g','first'),mv=('mv','sum'),yw=('yw','sum')); c['y']=c.yw/c.mv; c=c[c.mv>12]; c['arm']=c.det.map(dict(enumerate('ABCD')))
    x=c[c.y.abs()<20].sort_values('mv',ascending=False).drop_duplicates(['event_id','arm']).rename(columns=dict(arm='arm1',mv='mv1',y='y1',g='g1'))[['event_id','arm1','mv1','y1','g1']]; j=j.merge(x,on=['event_id','arm1'],how='left').merge(c.rename(columns=dict(arm='arm2',mv='mv2',y='y2',g='g2'))[['event_id','arm2','mv2','y2','g2']],on=['event_id','arm2'],how='left')
    pl=h[h.det>=4].copy(); pl['a']=(pl.det-4).map(dict(enumerate('ABCD')))
    for i in '12': j['i']=np.arange(len(j)); q=j[['i','event_id','arm'+i,'y'+i]].merge(pl[['event_id','a','mv','y']].rename(columns=dict(a='arm'+i)),on=['event_id','arm'+i]); q=q[(q.y-q['y'+i]).abs()<10]; j['pl'+i]=j.i.map(q.groupby('i').mv.max()).fillna(0.)
    O.append(j)
o=pd.concat(O,ignore_index=True); g=lambda a:[o[a+q].to_numpy(float) for q in '12']
P1,P2=[o[[f'p0_{x}{q}' for x in 'xyz']].to_numpy(float) for q in '12']; D1,D2=[o[[f'd_{x}{q}' for x in 'xyz']].to_numpy(float) for q in '12']; w=P2-P1; b=(D1*D2).sum(1); den=np.maximum(1-b*b,1e-9); s=((w*D1).sum(1)-b*(w*D2).sum(1))/den; t=(b*(w*D1).sum(1)-(w*D2).sum(1))/den; Q1=P1+s[:,None]*D1; Q2=P2+t[:,None]*D2; V_=(Q1+Q2)/2; o['doca']=np.linalg.norm(Q1-Q2,axis=1); o['s']=s; o['t']=t; CAP=np.array([-12.2,-35.,-5.7]); AX=np.array([-.082,1.,.097]); AX/=np.linalg.norm(AX); v=V_-CAP; o['vax']=np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1); o[['Vx','Vy','Vz']]=V_; o['open']=np.degrees(np.arccos(b.clip(-1,1)))
z=dict(AC=14.22,BD=-12.42,AB=22.,AD=10.,BC=-8.5,CD=-6.); o['pair']=np.where(o.arm1<o.arm2,o.arm1+o.arm2,o.arm2+o.arm1); zz=o.pair.map(z); o['late']=(o.y2-o.y1)+np.where(o.arm1<o.arm2,zz,-zz); e=np.sqrt(o.t_arr_err_ns2.astype(float).fillna(60)**2+400); o['pull']=(o.t_arr_ns2-o.late)/e; o['tok']=(o.pull.abs()<2.5)|(o.arm2=='B')
o=o[(o.late.abs()<8)|(o.late.between(150,600))|o.late.isna()]; o.to_parquet(f'part_{i0}.parquet'); pd.concat(N).assign(w=lambda q:pd.cut(q.ms,[8,12,26,76],right=False,labels=[0,1,2])).groupby(['arm','w'],observed=True).size().to_csv(f'ntrg_{i0}.csv'); print(len(o))
