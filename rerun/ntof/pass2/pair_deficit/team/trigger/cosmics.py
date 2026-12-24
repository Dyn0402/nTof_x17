"""Beam-off runs: gated tracks per arm-event, share with >=2 same-arm tracks, wall-independent. Needs live time/triggers from metadata."""
import pandas as pd,glob,numpy as np,pyarrow.parquet as pq,collections
C=collections.Counter(); runs=set(); trg=0
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/stage3_vt/tracks_run_*.parquet')):
    if '_cos_' not in f and 'stat090' in f: continue
    d=pq.read_table(f,columns=['event_id','arm','gated','x_t0','y_t0','t_since_flash_ns']).to_pandas(); d=d[d.t_since_flash_ns.isna()&d.gated.fillna(False).astype(bool)&(d.x_t0<=300)&(d.y_t0<=300)]
    runs.add(f.split('tracks_')[1][:-8]); trg+=0
    n=d.groupby(['arm','event_id']).size()
    for a in 'ACD':
        if a in n.index.get_level_values(0): C[a,1]+=len(n[a]); C[a,2]+=(n[a]>=2).sum()
print(len(runs),sorted(runs)[:5]); print({k:v for k,v in C.items()}); print({a:C[a,2]/max(C[a,1],1) for a in 'ACD'})
