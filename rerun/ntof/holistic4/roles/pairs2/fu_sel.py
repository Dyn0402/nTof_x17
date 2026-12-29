"""fu_sel.py -- E2: A and C tracks of beam runs with the flags kept instead of cut (point_like, corner_fake, low_charge; gate = `gated`), 8-76 ms, events with both chambers. Output in the format of sel.py -> fu/cache/sel, then walls.py and pairs.py run in fu/"""
import sel,glob,os,numpy as np,pandas as pd,pyarrow.parquet as pq; from pathlib import Path
os.makedirs('fu/cache/sel',exist_ok=True); b=sel.b; C=sel.C+['gated_uncensored','censored_window','b_box','d_hole','amp_norm']; n0=0
for f in sorted(glob.glob(sel.V+'tracks_run_*.parquet')):
    n=Path(f).stem[7:]; run=int(n.split('_')[1])
    if run<84 or os.path.exists(f'fu/cache/sel/{n}.parquet'): continue
    have=set(pq.read_schema(f).names); d=pd.read_parquet(f,columns=[c for c in C if c in have],filters=[('t_since_flash_ns','>=',8e6),('t_since_flash_ns','<',76e6)])
    for c in C:
        if c not in d: d[c]=np.nan
    d=d[d.arm.isin(['A','C'])&b(d.gated)&b(d.angle_calibrated)].copy(); d['ms']=d.t_since_flash_ns/1e6
    for c in ('point_like','corner_fake','low_charge','censored_window'): d['F_'+c]=b(d[c])
    g=d.groupby('event_id').arm.transform('nunique'); d=d[g>=2].drop(columns=['gated','gated_uncensored','point_like','corner_fake','low_charge','censored_window','b_box','d_hole','d_early','angle_calibrated','t_since_flash_ns']); d['cosmic']=False; d['run']=run; d['sub']=n.split('_',2)[2]; d.to_parquet(f'fu/cache/sel/{n}.parquet',index=False); n0+=d.event_id.nunique()
print('events with tracks in A and C, flags not cut:',n0)
