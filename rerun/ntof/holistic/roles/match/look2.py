from common import *; import pandas as pd,numpy as np
pd.set_option('display.width',220)
b=pd.read_csv('book1.csv'); print(b[b.s3_null_but_slim>0][['run','subrun','ntof_runs','s3_null_but_slim','s3_not_slim_events','n_slim']].to_string())
print(b[(b.dup_stage1>0)|(b.slim_not_stage1>0)|(b.s2dup_D>0)|(b.s3_flash>50)][['run','subrun','dup_stage1','slim_not_stage1','s2dup_D','s3_flash']])
print(b[['s2_A','s2_B','s2_C','s2_D','s3_rows']].min())
# trigtime vs slim
T='/media/ucla/work/ntof_pass1/context_r2/trigtime/'
r=b[b.s3_null_but_slim>0].iloc[0]
t=pd.read_parquet(f'{T}trigtime_{r.run}_{r.subrun}.parquet'); e=pd.concat([pd.read_parquet(f) for f in glob.glob(f'slimev/{r.run}_{r.subrun}_2*_events.parquet')]); print(len(t),len(e),t.columns.tolist())
x=pd.read_parquet(f'/media/ucla/work/ntof_pass2/stage3_vt/tracks_{r.run}_{r.subrun}.parquet',columns=['event_id','t_since_flash_ns','is_flash','arm','gated','bunch','tag']); k=x[x.t_since_flash_ns.isna()&x.event_id.isin(e.eventId)]; print(k.head(),k.arm.value_counts(),k.is_flash.value_counts(dropna=False))
print(e.set_index('eventId').loc[k.event_id.unique()].describe().T)
