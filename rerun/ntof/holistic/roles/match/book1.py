"""book1.py -- per sub-run bookkeeping: DREAM ids -> stage 1 -> slim -> stage 2 (per arm) -> stage 3 view (per arm).  -> book1.csv, bunch_all.parquet"""
from common import *
import numpy as np, pandas as pd, pyarrow.parquet as pq
S1='/media/ucla/work/ntof_pass1/context_r2/stage1'; TT='/media/ucla/work/ntof_pass1/context_r2/trigtime'
P2='/media/ucla/work/ntof_pass2'
rows=[]; bb=[]; gaps=[]
for run,sub in subruns():
    r=dict(run=run,subrun=sub)
    fs=sorted(glob.glob(f'{HERE}/slimev/{run}_{sub}_2*_events.parquet'))
    ev=[]
    for f in fs:
        nt=int(f.split('_')[-2]); e=pd.read_parquet(f); e['ntof_run']=nt; ev.append(e)
        b=pd.read_parquet(f.replace('_events','_bunches')); b['ntof_run']=nt; b['run']=run; b['subrun']=sub; bb.append(b)
    ev=pd.concat(ev) if ev else pd.DataFrame(columns=['eventId','is_flash','matched','bunch','ntof_run','t_pred_ns'])
    s=pd.read_parquet(f'{S1}/candidates_{run}_{sub}.parquet',columns=['eventId','tag','is_flash','matched','bunch','n_hits']) 
    ids=s.eventId.to_numpy(); u=np.unique(ids)
    r.update(n_tag=s.tag.nunique(),id_min=u[0],id_max=u[-1],n_stage1=len(s),dup_stage1=len(ids)-len(u),id_missing=int(u[-1]-u[0]+1-len(u)),
             ntof_runs=';'.join(str(x) for x in sorted(set(ev.ntof_run))),n_slim=len(ev),dup_slim=int(ev.eventId.duplicated().sum()),
             slim_not_stage1=int((~ev.eventId.isin(u)).sum()), stage1_not_slim=int((~np.isin(u,ev.eventId)).sum()))
    B=[x for x in bb if x.run.iloc[0]==run and x.subrun.iloc[0]==sub]
    B=pd.concat(B) if B else None
    if B is not None:
        hb=B.has_beam.astype(bool) if 'has_beam' in B else B.n_triggers>0
        r.update(n_bunch=len(B),n_bunch_empty=int((~hb).sum()),trig_empty_pulse=int(B.n_triggers[~hb].sum()),n_bunch_unfitted=int((hb&~B.fitted.astype(bool)).sum()),trig_unfitted=int(B.n_triggers[hb&~B.fitted.astype(bool)].sum()))
    fl=ev.is_flash.astype(bool)
    r.update(n_flash=int(fl.sum()),n_phys=int((~fl).sum()),n_match=int((ev.matched.astype(bool)&~fl).sum()),tnull=int(ev.t_pred_ns.isna().sum()))
    r['trig_no_bunch']=r['stage1_not_slim']-r.get('trig_empty_pulse',0)
    d=np.diff(u); g=np.nonzero(d>1)[0]
    if len(g): gaps.append(pd.DataFrame(dict(run=run,subrun=sub,before=u[g],after=u[g+1],n=d[g]-1)))
    for a in 'ABCD':
        f=f'{P2}/reco_tree/{run}/{sub}/mx17_{a}/events_prelim.parquet'
        try:
            q=pd.read_parquet(f,columns=['event_id']).event_id; r['s2_'+a]=len(q); r['s2dup_'+a]=int(q.duplicated().sum()); r['s2_not_s1_'+a]=int((~q.isin(u)).sum())
        except Exception as x: r['s2_'+a]=-1
    f=f'{P2}/stage3_vt/tracks_{run}_{sub}.parquet'
    if os.path.exists(f):
        t=pd.read_parquet(f,columns=['event_id','tag','arm','track_id','gated','t_since_flash_ns','is_flash'])
        t['gated']=t.gated.fillna(False).astype(bool); k=t.t_since_flash_ns.isna()
        r.update(s3_rows=len(t),s3_dup=int(t.duplicated(['tag','event_id','arm','track_id']).sum()),s3_null=int(k.sum()),s3_gated=int(t.gated.sum()),s3_gated_null=int((t.gated&k).sum()),s3_flash=int((t.is_flash==1).sum()),
            s3_not_slim_events=int(t.event_id[k].nunique()), s3_null_but_slim=int(t.event_id[k].isin(ev.eventId).sum()))
        for a in 'ABCD':
            x=t[t.arm==a]; r['s3ev_'+a]=x.event_id.nunique(); r['s3gev_'+a]=x.event_id[x.gated].nunique()
    else: r['s3_rows']=-1
    rows.append(r)
pd.DataFrame(rows).to_csv(HERE+'/book1.csv',index=False); pd.concat(bb).to_parquet(HERE+'/bunch_all.parquet'); pd.concat(gaps).to_csv(HERE+'/idgaps.csv',index=False)
