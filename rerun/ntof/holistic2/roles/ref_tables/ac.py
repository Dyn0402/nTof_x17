"""ac.py -- the same line test on A-C and C-D/A-D free pair A-C: C tested against the line, selected with A (method bias) -> cache/ac.parquet"""
from cm import *; import pandas as pd,numpy as np
R=[]
for f in sorted(glob.glob('cache/acd/run_*stat*.parquet')):
    d=pd.read_parquet(f,columns=['event_id','arm','x_local','y_local','tanx','tany','t_since_flash_ns','gated','low_charge','wall_A','wall_C']); d=d[d.gated.astype(bool)&~d.low_charge&(d.t_since_flash_ns>12e6)]; a,c=d[d.arm=='A'],d[d.arm=='C']; R.append(a.merge(c[['event_id','x_local','y_local','tanx','tany']],on='event_id',suffixes=('','_o')).assign(run=int(f.split('_')[1])))
pd.concat(R,ignore_index=True).to_parquet('cache/ac.parquet',index=False)
