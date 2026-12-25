"""legs.py -- all stage-2 candidates (selected or not) of the late own-arm two-track events, of the beam-off two-track events and of a sample of late one-track events -> cand_{beam,cosmic,single}.parquet, pairs lists ev_{...}.parquet"""
import sys,os; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs/r2','/media/ucla/work/ntof_pass2/holistic/pairs']
import pandas as pd,numpy as np; from concurrent.futures import ProcessPoolExecutor
P='/media/ucla/work/ntof_pass2/'; O=P+'holistic/close/'
C=['event_id','plane','rank','p0','t0','tan_theta','chi2','dof','q_sum','q_u50','q_u90','n_strips','n_seed','n_dropped','n_flagged_strips','n_sat_strips','n_candidates','slope_reliable','plausible','rescued','split_child','split_replaced','split_dchi2','q_profile','n_sig5','q_sig5','track_id','track_gated','ftst']
def one(j):
    run,sub,tag,a,ids=j; f=f'{P}stage2/{run}/{sub}/{a}/{run}_{sub}_{tag}_{a}.candidates.parquet'
    if not os.path.exists(f): return None
    c=pd.read_parquet(f,columns=C,filters=[('event_id','in',ids)]); c['run']=run; c['subrun']=sub; c['tag']=tag; c['arm']=a; return c
def go(E,nm):
    js=[(*k,g.event_id.astype(int).tolist()) for k,g in E.drop_duplicates(['tag','arm','event_id']).groupby(['run','subrun','tag','arm'])]
    with ProcessPoolExecutor(6) as ex: R=pd.concat([x for x in ex.map(one,js,chunksize=16) if x is not None and len(x)])
    R.to_parquet(O+f'cand_{nm}.parquet',index=False); print(nm,len(E),'legs',len(js),'files',len(R),'candidates',flush=True)
if __name__=='__main__':
    import lib
    b=pd.read_parquet(P+'holistic/pairs/r2/own_pairs.parquet'); b=b[b.ms.between(25,76)]; keep=['run','subrun','tag','arm','event_id','track_id','ms','x_local','y_local','tanx','tany','q_total','dca_source_mm','low_charge','tb','Xq5','Yq5','ev']
    for c in ('run','subrun','tag','arm'): b[c]=b[c].astype(str)
    b[keep].to_parquet(O+'ev_beam.parquet',index=False); go(b,'beam')
    c=pd.read_parquet(P+'holistic/pairs/r2/pairs_tb_cosmic.parquet'); m=lib.load(['track_id'],arms='AC',cosmic=True,sel=False).drop_duplicates('ev').set_index('ev')
    c=c[c.n==2].copy(); c['tag']=c.ev.map(m.tag.astype(str)); c['subrun']=c.ev.map(m.subrun.astype(str)); assert c.tag.notna().all(); 
    for k in ('run','arm'): c[k]=c[k].astype(str)
    c[keep].to_parquet(O+'ev_cosmic.parquet',index=False); go(c,'cosmic')
    s=lib.load(['track_id','x_local','y_local','tanx','tany','q_total','dca_source_mm','low_charge'],arms='AC',lo=25.,sel=False); s=s[s.gated&s.angle_calibrated&(s.ms<76)]; s=s[s.groupby(['ev','arm']).ms.transform('size')==1]; t=s.tag.drop_duplicates().sample(400,random_state=2); s=s[s.tag.isin(t)].sample(40000,random_state=1)
    for k in ('run','subrun','tag','arm'): s[k]=s[k].astype(str)
    s.drop(columns=['sub']).to_parquet(O+'ev_single.parquet',index=False); go(s,'single')
