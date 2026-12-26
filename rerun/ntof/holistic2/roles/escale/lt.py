"""lt.py -- late single tracks (> 26 ms) of all arms with the amplitudes of both plastic bars and the wall groups of their arm. A C D: stage3_r4 gated; B: bdrift's tracks, quality I-III and clean. Own arm fires the (emulated) trigger.
-> /media/dylan/data/x17/holistic2/escale/lt.parquet (u, v at the strips in the structure frame, slopes, p1, p2, s0..s3 in mV)"""
import sys,os,glob,re,time,numpy as np,pandas as pd; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ntof_calorimetry import scint_cal as S
T='/media/ucla/work/ntof_pass2/holistic2/tables/stage3_r4/'; SL='/media/ucla/work/ntof_pass1/context_r2/slim/'; ARM='ABCD'; U0=dict(A=-16.35,B=-15.75,C=-17.3,D=-15.5); O=[]
B=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic2/bdrift/out/b_tracks.parquet',columns=['run','subrun','event_id','ms','quality','clean','x_local','y_local','tanx','tany'],filters=[('ms','>',26.)]); B=B[B.clean&B.quality.isin(['I','II','III'])]; B['run']=B.run.astype(str).str.extract(r'(\d+)')[0].astype(int); GB=dict(list(B.groupby(['run','subrun'],observed=True)))
fs=sorted(glob.glob(T+'tracks_run_*.parquet')); t0=time.time(); print(len(fs),len(B),flush=True); C=['arm','event_id','gated','t_since_flash_ns','x_local','y_local','tanx','tany']
for i,f in enumerate(fs):
    m=re.search(r'tracks_(run_(\d+)_(stat\d+_\d+))\.parquet',f)
    if not m or int(m[2])<84 or not os.path.exists(SL+f'ntof_hits_{m[1]}.parquet'): continue
    d=pd.read_parquet(f,columns=C,filters=[('t_since_flash_ns','>',26e6),('gated','==',True)]); d=d[d.arm.isin(['A','C','D'])].rename(columns={'t_since_flash_ns':'ms'}); d['ms']/=1e6; b=GB.get((int(m[2]),m[3]))
    if b is not None: d=pd.concat([d.drop(columns='gated'),b[['event_id','ms','x_local','y_local','tanx','tany']].assign(arm='B')])
    if not len(d): continue
    d=d.assign(arm=d.arm.astype(str)); d=d[d.groupby(['event_id','arm']).arm.transform('size')==1]
    h=pd.read_parquet(SL+f'ntof_hits_{m[1]}.parquet',columns=['eventId','det','detn','dt_ns','amp','satuflag','is_control'],filters=[('dt_ns','>=',-100.),('dt_ns','<=',60.),('is_control','==',0),('det','<',8)]); h=h[h.eventId.isin(d.event_id.unique())&(h.detn>=1)&(h.detn<=8)]
    if not len(h): continue
    h['k']=np.where(h.det<4,h.detn-1,8+h.detn-1).astype(int); h=h[h.k<10]; h['amp']=h.amp*.0306; w=h.assign(arm=np.array(list(ARM))[h.det.to_numpy(int)%4]).pivot_table(index=['eventId','arm'],columns='k',values='amp',aggfunc='max').reindex(columns=range(10)).fillna(0.); sat=h[(h.det>=4)&(h.satuflag>0)].eventId.unique()
    q=pd.DataFrame({'p1':w[8],'p2':w[9],**{f's{g}':w[2*g]+w[2*g+1] for g in range(4)}}).reset_index().rename(columns={'eventId':'event_id'}); d=d.merge(q,on=['event_id','arm']); d=d[~d.event_id.isin(sat)]; a=d.arm.to_numpy(); r=int(m[2])
    ep=np.array([[S.edge(f'{x}{j}') for j in(1,2)] for x in ARM]); ew=np.array([[S.edge(f'W{x}{j}',r) for j in(1,2,3,4)] for x in ARM]); ia=np.array([ARM.index(x) for x in a]); ok=(d[['p1','p2']].to_numpy()>ep[ia]).any(1)&(d[['s0','s1','s2','s3']].to_numpy()>ew[ia]).any(1)
    O.append(d[ok].assign(run=r).drop(columns=[c for c in('gated',) if c in d]).astype({c:'f4' for c in('ms','x_local','y_local','tanx','tany','p1','p2','s0','s1','s2','s3')}))
    if i%40==0: print(i,sum(map(len,O)),f'{time.time()-t0:.0f}s',flush=True)
O=pd.concat(O); O['u']=O.x_local+O.arm.map(U0); O['arm']=O.arm.astype('category'); O.to_parquet('/media/dylan/data/x17/holistic2/escale/lt.parquet',index=False); print(O.arm.value_counts())
