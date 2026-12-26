"""ev2.py -- cache/ev.parquet: one row per matched beam trigger (runs >= 84) with absolute time, ms, scintillator flags of B, and which chambers have a gated track."""
import os,warnings;warnings.filterwarnings('ignore')
import glob,numpy as np,pandas as pd,pyarrow.parquet as pq
D='/media/ucla/work/ntof_pass1/context_r2/'; r=pd.read_parquet('cache/burst.parquet').set_index(['run','sub','bunch']); out=[]
for f in sorted(glob.glob(D+'stage1/candidates_run_*_stat*.parquet')):
    s=f.split('candidates_')[1]; p=s[:-8].split('_'); run=int(p[1]); sub='_'.join(p[2:])
    if run<79: continue
    if not os.path.exists(D+f'trigtime/trigtime_{s}'): print('no trigtime',s); continue
    d=pq.read_table(f,columns=['eventId','bunch','is_flash','coinc_A','coinc_B','wall_B','plastic_B','coinc_C','coinc_D','tag']).to_pandas(); d=d[d.bunch.notna()]
    q=pd.read_parquet(D+f'trigtime/trigtime_{s}',columns=['eventId','t_dream_ns']).drop_duplicates('eventId').set_index('eventId').t_dream_ns; d['ms']=(d.eventId.map(q)/1e6).astype('float32'); d=d[~d.is_flash.astype(bool)&d.ms.notna()]
    try: x=r.loc[(run,sub)]
    except KeyError: print('no bursts',run,sub); continue
    d['t']=d.bunch.astype(int).map(x.t).to_numpy(); d['bunch']=d.bunch.astype('int32'); d['run']=np.int16(run); d['sub']=sub
    for k in ('coinc_A','coinc_B','wall_B','plastic_B','coinc_C','coinc_D'): d[k]=d[k].fillna(False).astype(bool)
    d['ev']=d.eventId.astype('int32'); d['tag']=d.tag.astype(str); out.append(d.drop(columns=['eventId','is_flash']))
E=pd.concat(out,ignore_index=True)
G=pd.read_parquet('cache/b.parquet',columns=['tag','ev']).drop_duplicates(); G['has']=True; E=E.merge(G,on=['tag','ev'],how='left'); E['has']=E.has.fillna(False).astype(bool)
for c in ('sub','tag'): E[c]=E[c].astype('category')
E=E[E.t.notna()].sort_values(['t','ev']); E.to_parquet('cache/ev.parquet'); print(len(E),E[E.ms>20].coinc_B.sum(),E[(E.ms>20)&E.coinc_B].has.mean())
