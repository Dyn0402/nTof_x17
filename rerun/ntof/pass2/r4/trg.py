"""trg.py PART NPART -- the full trigger list: one row per trigger RECORDED by DREAM in the production sub-runs (25,567,702), with and without Micromegas hits, with its wall-clock time and the rebuilt flags.
-> triggers/triggers_<run>_<sub>.parquet (+ .json).  Columns: README in FINDINGS.txt"""
import sys,os,glob,json,time,numpy as np,pandas as pd
from pathlib import Path
from sept26_prelim_analysis import ntof_center as NC
M='/media/ucla/work/ntof_pass2/holistic/match/'; C2='/media/ucla/work/ntof_pass1/context_r2/'; REPO=Path('/home/dylan/PycharmProjects/nTof_x17'); F=NC.mv_factors(REPO)
CL=pd.read_csv('cache/clock.csv').set_index(['run','subrun']).t0
def one(run,sub):
    d=pd.read_parquet(f'{M}alltrig/{run}_{sub}.parquet'); d['tag']=d.tag.astype(str); n0=len(d); d=d.sort_values(['ts','eventId']).drop_duplicates('eventId')
    t=d.ts.to_numpy()*10; br=np.cumsum(np.r_[0,np.diff(t)>5e8]); d['burst']=br.astype('int32'); d['t_burst_ns']=(t-pd.Series(t).groupby(br).transform('first').to_numpy()).astype(float); d['t_wall']=CL[(int(run[4:]),sub)]+d.ts*1e-8
    s=pd.read_parquet(f'{C2}stage1/candidates_{run}_{sub}.parquet',columns=['eventId','n_hits']).drop_duplicates('eventId'); d=d.merge(s,on='eventId',how='left'); d['no_mm_hit']=d.n_hits.isna()
    e=pd.concat([pd.read_parquet(x,columns=['eventId','bunch','is_flash','matched','t_dream_ns','t_pred_ns']).assign(ntof_run=int(x.split('_')[-2])) for x in glob.glob(f'{M}slimev/{run}_{sub}_2*_events.parquet')]); e['eventId']=e.eventId.astype('int64'); e=e.sort_values('eventId').drop_duplicates('eventId').reset_index(drop=True)
    k=e[e.is_flash==0].reset_index(drop=True); k['bunch_key']=k.ntof_run.astype('int64')*100000+k.bunch
    h=pd.read_parquet(f'{C2}slim/ntof_hits_{run}_{sub}.parquet',columns=['eventId','det','detn','dt_ns','amp','is_control','tof'],filters=[('dt_ns','>',-120.),('dt_ns','<',120.)])
    fl,info=NC.trigger_flags(k,h,F); d=d.merge(e,on='eventId',how='left').merge(fl,on='eventId',how='left')
    g=d.groupby('burst'); B=g.agg(n=('ts','size'),bunch=('bunch','median'),ntof_run=('ntof_run','median')); d['bb']=B.bunch.reindex(d.burst).notna().to_numpy(); big=(B.n>=20).reindex(d.burst).to_numpy(); ins=d.bunch.notna()
    off=(d.t_dream_ns-d.t_burst_ns).groupby(d.burst).median(); d['shift']=off.reindex(d.burst).to_numpy(); wasnull=d.bunch.isna()
    # a trigger without a Micromegas hit takes the bunch of its burst and the time of its own DREAM time stamp
    fill=wasnull&d.bb; d.loc[fill,'bunch']=B.bunch.reindex(d.burst).to_numpy()[fill]; d.loc[fill,'ntof_run']=B.ntof_run.reindex(d.burst).to_numpy()[fill]; d.loc[fill,'t_dream_ns']=(d.t_burst_ns+d['shift'])[fill]
    d['reason']=np.select([ins&(d.is_flash==1),ins&(d.matched==1),ins,d.no_mm_hit&d.bb,d.bb,~d.bb&big&d.no_mm_hit,~d.bb&big],['flash','matched','unmatched','zero_hit','other_in_bunch','burst_no_ntof_zero','burst_no_ntof'],'small_burst')
    d['is_flash']=(d.is_flash==1); d['in_bunch']=d.bb; d['matched']=d.matched==1; d['has_flags']=d.trig_arm.notna(); d['trig_arm']=d.trig_arm.fillna(-1).astype('int8')
    for c in fl.columns:
        if fl[c].dtype==bool: d[c]=d[c].astype('boolean').fillna(False).astype(bool)
        elif c.startswith('n_'): d[c]=d[c].fillna(0).astype('int8')
    I=pd.concat([pd.read_parquet(x,columns=['bunch','intensity_e10','has_beam']).assign(ntof_run=int(x.split('_')[-2])) for x in glob.glob(f'{M}slimev/{run}_{sub}_2*_bunches.parquet')]).drop_duplicates(['ntof_run','bunch']); d=d.merge(I,on=['ntof_run','bunch'],how='left')
    d=d.rename(columns={'eventId':'event_id','t_dream_ns':'t_since_flash_ns'}); d['run']=run; d['subrun']=sub; d['ntof_run']=d.ntof_run.astype('Int32'); d['bunch']=d.bunch.astype('Int32'); d['n_hits']=d.n_hits.fillna(0).astype('int32'); d['has_beam']=d.has_beam==1
    K=['run','subrun','tag','event_id','burst','t_burst_ns','t_wall','ntof_run','bunch','in_bunch','intensity_e10','has_beam','t_since_flash_ns','is_flash','matched','reason','n_hits','no_mm_hit','has_flags','trig_arm']+[f'{x}_{a}' for x in('trig','wall','plastic','liq','coinc','wall_mv','plastic_mv') for a in 'ABCD']+['n_coinc_arms','n_wall_arms']
    for c in('run','subrun','tag','reason'): d[c]=d[c].astype('category')
    os.makedirs('triggers',exist_ok=True); d.sort_values('event_id')[K].to_parquet(f'triggers/triggers_{run}_{sub}.parquet',index=False,compression='zstd')
    q=dict(run=run,subrun=sub,n_rec=n0,n=len(d),arm_latency=info['arm_latency'].round(2).tolist(),n_fallback=info['n_fallback'],**{f'n_{a}':int(b) for a,b in d.reason.value_counts().items()},worst_shift_ms=float(np.nanmax(np.abs(off))/1e6)); json.dump(q,open(f'triggers/triggers_{run}_{sub}.json','w')); return q
if __name__=='__main__':
    L=sorted(os.path.basename(f)[:-8] for f in glob.glob(M+'alltrig/*.parquet')); p,q=int(sys.argv[1]),int(sys.argv[2])
    for x in L[p::q]:
        if os.path.exists(f'triggers/triggers_{x}.json'): continue
        t=time.time(); r=one(x[:x.index('_',4)],x[x.index('_',4)+1:]); print(r,round(time.time()-t,1),flush=True)
