import glob,numpy as np,pandas as pd,pyarrow.parquet as pq; from pathlib import Path
V='/media/ucla/work/ntof_pass2/stage3_r5/'; B=np.r_[8:27,30,35,40,50,60,76]; O=np.zeros((2,len(B)-1))
for f in sorted(glob.glob(V+'tracks_run_*.parquet')):
    if int(Path(f).stem.split('_')[2])<84: continue
    d=pd.read_parquet(f,columns=['event_id','tag','arm','t_since_flash_ns','trig_arm','gated','point_like','corner_fake','low_charge','angle_calibrated']); b=lambda c:d[c].astype('boolean').fillna(False).astype(bool); d=d[b('gated')&b('angle_calibrated')&~b('point_like')&~b('corner_fake')&~b('low_charge')&d.arm.isin(['A','C'])]; d=d[d.trig_arm==d.arm.map({'A':0,'C':2})].drop_duplicates(['event_id','tag','arm'])
    for i,a in enumerate('AC'): O[i]+=np.histogram(d.t_since_flash_ns[d.arm==a]/1e6,B)[0]
pd.DataFrame(dict(lo=B[:-1],hi=B[1:],A=O[0],C=O[1])).to_csv('tr.csv',index=False); print(pd.read_csv('tr.csv'))
