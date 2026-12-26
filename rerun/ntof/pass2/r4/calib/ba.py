"""ba.py PART NPART -- counts for the before/after table, sub-run by sub-run -> cache/ba/<key>.json.  before = stage3_vt flags with stage-1 denominators; after = stage3_r4 with the full trigger list."""
import sys,glob,os,json,numpy as np,pandas as pd
TB=np.array([8,12,16,20,26,35,50,76.]); os.makedirs('cache/ba',exist_ok=True); p,q=int(sys.argv[1]),int(sys.argv[2])
C=['event_id','arm','track_id','gated','gated_r3','t_since_flash_ns','dca_source_mm','low_charge','coinc_this_arm','coinc_this_arm_old','trig_this_arm','point_like','corner_fake','d_early','hv_ok','x_split_child','y_split_child','chi2_ex','q_rel','t_arr_ns','f_min']+[f'coinc_{a}' for a in 'ABCD']+[f'coinc_{a}_old' for a in 'ABCD']
import trackcols as TC
def h(x,w=None): return np.histogram(x,TB,weights=w)[0].tolist()
for f in sorted(glob.glob('stage3_r4/*stat*.parquet'))[p::q]:
    k=os.path.basename(f)[7:-8]
    if os.path.exists(f'cache/ba/{k}.json'): continue
    d=pd.read_parquet(f,columns=C,filters=[[('gated_r3','==',True)],[('gated','==',True)]]); d['ms']=d.t_since_flash_ns/1e6; T=pd.read_parquet(f'triggers/triggers_{k}.parquet',columns=['event_id','t_wall','t_since_flash_ns','is_flash','in_bunch','no_mm_hit','has_flags']+[f'trig_{a}' for a in 'ABCD']+[f'coinc_{a}' for a in 'ABCD']); T=T[~T.is_flash&T.in_bunch]; T['ms']=T.t_since_flash_ns/1e6; o={}
    s1=pd.read_parquet(f'/media/ucla/work/ntof_pass1/context_r2/stage1/candidates_{k}.parquet',columns=['eventId']+[f'coinc_{a}' for a in 'ABCD']).drop_duplicates('eventId').set_index('eventId')
    for a in 'ABCD': T[f'old_{a}']=T.event_id.map(s1[f'coinc_{a}']).fillna(False).astype(bool)
    for a in 'ABCD':
        ok=TC.hv_ok(T.t_wall,a) if a!='B' else np.ones(len(T),bool); x=d[(d.arm==a)&d.gated_r3]; r={}; y=d[(d.arm==a)&d.gated]
        r['trig_stage1']=h(T.ms[~T.no_mm_hit]); r['trig_all']=h(T.ms[ok]); r['own_old']=h(T.ms[T[f'old_{a}']]); r['own_new']=h(T.ms[T[f'trig_{a}']&ok]); r['coinc_new']=h(T.ms[T[f'coinc_{a}']&ok])
        e0=x.drop_duplicates('event_id'); e1=y.drop_duplicates('event_id'); r['ev_old']=h(e0.ms); r['ev_new']=h(e1.ms); own0=e0.coinc_this_arm_old.fillna(0).astype(int)==1; r['evown_old']=h(e0.ms[own0]); r['evown_new']=h(e1.ms[e1.trig_this_arm]); r['evcoinc_new']=h(e1.ms[e1.coinc_this_arm.fillna(0).astype(int)==1])
        z=y[~y.point_like&~y.corner_fake&~y.d_early]; r['ev_clean']=h(z.drop_duplicates('event_id').ms); r['point']=h(y.ms[y.point_like]); r['corner']=h(y.ms[y.corner_fake]); r['tracks_new']=h(y.ms)
        for nm,w,c in (('old',x,x.coinc_this_arm_old.fillna(0).astype(int)==1),('new',y,y.trig_this_arm),('clean',z,z.trig_this_arm)):
            w=w[c&~w.low_charge.fillna(False).astype(bool)]; n=w.groupby('event_id').track_id.transform('size'); r['n1_'+nm]=h(w.ms[n>=1].groupby(w.event_id).first()); g=w[n==2].groupby('event_id').ms.first(); r['n2_'+nm]=h(g)
            u=w.dca_source_mm; r['near_'+nm]=h(w.ms[u<40]); r['in15_'+nm]=h(w.ms[u<15]); r['far_'+nm]=h(w.ms[u>60]); r['trk_'+nm]=h(w.ms)
        # the flag against tracks that point to the source, and the wrong-bunch control: flag of the trigger nearest in time in the next bunch
        o[a]=r
    json.dump(o,open(f'cache/ba/{k}.json','w'))
print('done')
