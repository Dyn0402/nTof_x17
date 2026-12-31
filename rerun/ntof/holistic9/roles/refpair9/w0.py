import glob,numpy as np,pandas as pd
R=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/stage3_r5/tracks_run_*.parquet')):
    if int(f.split('run_')[-1].split('_')[0])<84: continue
    c=['event_id','tag','arm','t_since_flash_ns','trig_arm','gated','point_like','corner_fake','low_charge','d_early','angle_calibrated','q_total','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_local','b_tanx','b_tany','wall_A','wall_B','wall_C','wall_D']
    import pyarrow.parquet as pq; h=set(pq.read_schema(f).names); d=pd.read_parquet(f,columns=[x for x in c if x in h]).reindex(columns=c); d['ms']=d.t_since_flash_ns.astype(float)/1e6; d=d[(d.ms>=26)&(d.ms<76)]
    if not len(d): continue
    for x in ('gated','point_like','corner_fake','low_charge','d_early','angle_calibrated','wall_A','wall_B','wall_C','wall_D'): d[x]=d[x].astype('boolean').fillna(False).astype(bool)
    b=(d.arm=='B').to_numpy(); g=d.gated&~d.point_like&~d.corner_fake&~d.low_charge&~d.d_early&(d.angle_calibrated|b); d=d[g].copy(); b=(d.arm=='B').to_numpy()
    if b.sum()>3: s=np.sign(np.corrcoef(d.x_local[b].astype(float),d.p0_z[b].astype(float))[0,1]); d.loc[b,'d_x']=-1.; d.loc[b,'d_y']=d.b_tany[b]; d.loc[b,'d_z']=s*d.b_tanx[b]
    d['trg']=d.trig_arm.fillna(-1).astype(int).map({0:'A',1:'B',2:'C',3:'D'}); d=d[(d.trg==d.arm)].sort_values('q_total',ascending=False).drop_duplicates(['event_id','tag']); d['run']=f.split('tracks_')[-1][:-8]; R.append(d[['run','event_id','tag','arm','ms','p0_x','p0_y','p0_z','d_x','d_y','d_z','wall_A','wall_B','wall_C','wall_D']])
d=pd.concat(R); P=d[['p0_x','p0_y','p0_z']].to_numpy(float); D=d[['d_x','d_y','d_z']].to_numpy(float); AX=np.array([-.082,1.,.097]); AX/=np.linalg.norm(AX); n=np.cross(D,AX); n/=np.linalg.norm(n,axis=1)[:,None]; d['c']=np.abs(((P-[-12.2,-35.,-5.7])*n).sum(1)); d.drop(columns=['p0_x','p0_y','p0_z','d_x','d_y','d_z']).to_parquet('trig.parquet'); print(d.groupby('arm')[['wall_A','wall_B','wall_C','wall_D']].agg(['size','mean']).round(5).to_string()); print(d.groupby('arm').c.describe().round(1))
