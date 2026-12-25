"""nul.py -- stage-3 rows without time since flash, by reason -> null.csv"""
from common import *; import pandas as pd,numpy as np
r=[]
for run,sub in subruns():
    t=pd.read_parquet(f'/media/ucla/work/ntof_pass2/stage3_vt/tracks_{run}_{sub}.parquet',columns=['event_id','t_since_flash_ns','gated']); t=t[t.t_since_flash_ns.isna()]
    if not len(t): continue
    s1=pd.read_parquet(f'/media/ucla/work/ntof_pass1/context_r2/stage1/{[x for x in os.listdir("/media/ucla/work/ntof_pass1/context_r2/stage1") if run in x and sub in x and x.endswith('.parquet') and not x.startswith('.')][0]}',columns=['eventId']).eventId.values
    f=set(pd.concat([pd.read_parquet(x,columns=['eventId']) for x in glob.glob(f'slimev/{run}_{sub}_*_events.parquet')]).eventId); i1=t.event_id.isin(s1).values; i2=t.event_id.isin(f).values
    r.append((run,sub,len(t),t.gated.sum(),(~i1).sum(),(i1&~i2).sum(),i2.sum(),(~i1&t.gated).sum(),(i1&~i2&t.gated).sum(),(i2&t.gated).sum()))
R=pd.DataFrame(r,columns='run subrun rows gated not_in_stage1 no_bunch time_table_missing g_not_in_stage1 g_no_bunch g_time_table'.split()); R.to_csv('null.csv',index=False); print(R.select_dtypes('number').sum()); print(R.sort_values('rows',ascending=False).head(6))
