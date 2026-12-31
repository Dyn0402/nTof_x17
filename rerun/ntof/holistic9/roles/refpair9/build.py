"""refpair9 own rebuild: good tracks per event, neighbour pairs (trigger arm first), wall clusters; and the wall-only table."""
import glob,sys,numpy as np,pandas as pd,pyarrow.parquet as pq
i0,n0=map(int,sys.argv[1:]); V='/media/ucla/work/ntof_pass2/stage3_r5/'; H='/media/ucla/work/ntof_pass2/holistic4/pairs2/cache/hits/'
fl=['gated','point_like','corner_fake','low_charge','d_early','angle_calibrated']; num=['p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','b_tanx','b_tany','t_arr_ns','t_arr_err_ns','q_rel','q_total','drift_len_mm','x_n_strips','y_n_strips','chi2dof_x']
PR=[];WL=[]
for f in [f for f in sorted(glob.glob(V+'tracks_run_*.parquet')) if int(f.split('run_')[-1].split('_')[0])>=84][i0::n0]:
    n=f.split('tracks_')[-1][:-8]; have=set(pq.read_schema(f).names); c=['event_id','tag','arm','track_id','t_since_flash_ns','trig_arm']+fl+num
    d=pd.read_parquet(f,columns=[x for x in c if x in have]).reindex(columns=c); d['ms']=d.t_since_flash_ns.astype(float)/1e6; d=d[(d.ms>=8)&(d.ms<76)]
    if not len(d): continue
    B0=d.arm=='B'; k=B0&d.b_tanx.notna()
    for x in fl: d[x]=d[x].astype('boolean').fillna(False).astype(bool)
    ok=d.gated&~d.point_like&~d.corner_fake&~d.low_charge&~d.d_early&(d.angle_calibrated|B0); d=d[ok].copy()
    b=(d.arm=='B').to_numpy(); 
    if b.sum()>3: s=np.sign(np.corrcoef(d.x_local[b].astype(float),d.p0_z[b].astype(float))[0,1]); d.loc[b,'d_x']=-1.; d.loc[b,'d_y']=d.b_tany[b]; d.loc[b,'d_z']=s*d.b_tanx[b]
    d=d[np.isfinite(d[['d_x','d_y','d_z']].astype(float)).all(axis=1)]; D=d[['d_x','d_y','d_z']].to_numpy(float); P=d[['p0_x','p0_y','p0_z']].to_numpy(float); D/=np.linalg.norm(D,axis=1)[:,None]; D*=np.where((D*P)[:,[0,2]].sum(1)<0,-1,1)[:,None]; d[['d_x','d_y','d_z']]=D
    d['trg']=d.trig_arm.fillna(-1).astype(int).map({0:'A',1:'B',2:'C',3:'D'}); d['run']=n; K=['run','event_id','tag']; keep=K+['arm','track_id','ms']+num
    try: h=pd.read_parquet(H+n+'.parquet')
    except FileNotFoundError: continue
    a=d[d.trg==d.arm]; w=h[(h.det<4)&h.event_id.isin(a.event_id)].copy(); w['g']=(w.dn-1)//2; w['e']=w.dn%2; w['arm']=np.array(list('ABCD'))[w.det]; w=w.sort_values(['event_id','arm','g','y'])
    w['c']=((w.y.diff()>12)|(w.event_id!=w.event_id.shift())|(w.arm!=w.arm.shift())|(w.g!=w.g.shift())).cumsum(); w['yw']=w.y*w.mv
    c=w.groupby('c').agg(event_id=('event_id','first'),arm=('arm','first'),g=('g','first'),mv=('mv','sum'),mx=('mv','max'),n=('mv','size'),ends=('e','nunique'),yw=('yw','sum')); c['y']=c.yw/c.mv; c=c[c.mv>8].drop(columns='yw')
    own=c[(c.y.abs()<20)&(c.mv>12)].sort_values('mv',ascending=False).drop_duplicates(['event_id','arm'])
    j=a[keep].merge(d[keep].drop(columns='ms'),on=K,suffixes=('1','2')); j=j[(j.arm1!=j.arm2)&~(j.arm1+j.arm2).isin(['AC','CA','BD','DB'])]
    j=j.merge(own.rename(columns=dict(arm='arm1',mv='mv1',y='y1',g='g1'))[['event_id','arm1','mv1','y1','g1']],on=['event_id','arm1'],how='left').merge(c.rename(columns=dict(arm='arm2',mv='mv2',y='y2',g='g2'))[['event_id','arm2','mv2','y2','g2','ends']],on=['event_id','arm2'],how='left'); j['dt']=j.y2-j.y1; PR.append(j[(j.dt.abs()<40)|j.dt.isna()|j.dt.abs().between(150,600)])
    u=a.sort_values('q_total',ascending=False).drop_duplicates(['event_id','tag'])[['event_id','tag','arm','ms','p0_x','p0_y','p0_z','d_x','d_y','d_z','run']].rename(columns=dict(arm='arm1')); u=u.merge(own.rename(columns=dict(arm='arm1',y='y1',g='g1'))[['event_id','arm1','y1','g1']],on=['event_id','arm1'],how='left'); WL.append(u.assign(kind='trg'))
    q=u.merge(c.rename(columns=dict(arm='arm2',g='g2')),on='event_id'); q=q[(q.arm1!=q.arm2)]; q['dt']=q.y-q.y1; WL.append(q[(q.dt.abs()<40)|q.dt.abs().between(150,600)].assign(kind='wall'))
pd.concat(PR).to_parquet(f'pr_{i0}.parquet'); pd.concat(WL).to_parquet(f'wl_{i0}.parquet')
