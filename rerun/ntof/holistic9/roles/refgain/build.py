"""refgain: own table straight from stage 2 (one view at a time). Muons: all beam-off files, time = file-name stamp (local -> UTC) + position in the file.
Beam: single-track events later than 26 ms, |dca|<40 mm from tr.parquet, time = t_wall-2h. -> ev.parquet"""
import pandas as pd,numpy as np,glob,re,sys,os
from multiprocessing import Pool
B='/media/ucla/work/ntof_pass2/stage2/'
t=pd.read_parquet('../scout9/tr.parquet',columns=['run','tag','arm','event_id','t_since_flash_ns','t_wall','dca_source_mm','intensity_e10','q_rel'],filters=[('t_since_flash_ns','>',26e6)])
t=t[t.dca_source_mm<40].astype({'tag':str,'arm':str,'run':str}).drop_duplicates(['tag','arm','event_id'],keep=False); L={k:g.drop(columns=['tag','arm']) for k,g in t.groupby(['tag','arm'])}; del t
KEEP=['event_id','n_tracks','spark']+[f'{v}_{k}' for v in 'xy' for k in ('ok','p0','tan_theta','q_sum','q_u50','q_u90','q_uend','n_strips','n_sat_strips','n_flagged_strips','quality_ok','chi2','dof','w')]
def one(f):
    b=os.path.basename(f)[:-8]; arm=b[-1]; m=re.search(r'(\d{6}_\d\dH\d\d_\d+)',b); tag=m.group(1); cos='cosbounce' in f or 'cos_' in f
    run=int(re.search(r'run_(\d+)',b).group(1)); 
    if not cos and (tag,arm) not in L: return None
    d=pd.read_parquet(f)
    if len(d)==0: return None
    emax=d.event_id.max(); n0=len(d); d=d[[c for c in KEEP if c in d]]; d=d[(d.n_tracks==1)&d.x_ok.astype(bool)&d.y_ok.astype(bool)]
    if not cos: d=d.merge(L[(tag,arm)],on='event_id').drop(columns='run')
    if len(d)==0: return None
    c=pd.read_parquet(f[:-8]+'.candidates.parquet',columns=['event_id','plane','q_sum','q_profile'])
    for v in 'xy':
        q=c[c.plane==v].copy(); q=q.merge(d[['event_id',f'{v}_q_sum']],on='event_id'); q=q[np.isclose(q.q_sum,q[f'{v}_q_sum'])].drop_duplicates('event_id')
        p=np.array([np.r_[np.asarray(x,float),np.zeros(30)][:20] for x in q.q_profile]) if len(q) else np.zeros((0,20))
        for nm,s in (('n',slice(0,4)),('m',slice(4,8)),('f',slice(8,14))): q[f'{v}_{nm}']=p[:,s].sum(1)
        d=d.merge(q[['event_id',f'{v}_n',f'{v}_m',f'{v}_f']],on='event_id',how='left')
    d['tag']=tag; d['arm']=arm; d['run']=run; d['cos']=cos; d['emax']=emax; return d
if __name__=='__main__':
    F=[f for f in sorted(glob.glob(B+'run_*/*/[ACD]/*_[ACD].parquet'))]; F=[f for f in F if int(re.search(r'run_(\d+)',f).group(1))>=80]; print(len(F))
    with Pool(3) as p: r=[x for x in p.imap_unordered(one,F,chunksize=20) if x is not None]
    r=pd.concat(r,ignore_index=True); st=pd.to_datetime(r.tag.str[:12],format='%y%m%d_%HH%M').astype('int64')//10**9 if False else (pd.to_datetime(r.tag.str[:12],format='%y%m%d_%HH%M')-pd.Timestamp(0)).dt.total_seconds()
    r['stamp']=st-7200; r['fidx']=r.tag.str[13:].astype(int); r.to_parquet('ev.parquet'); print(r.groupby(['cos','arm']).size())
