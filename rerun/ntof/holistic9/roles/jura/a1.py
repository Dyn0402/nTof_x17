import pandas as pd,numpy as np
m=pd.read_parquet('../scout9/ac_all.parquet'); 
r=pd.read_parquet('/home/dylan/PycharmProjects/nTof_x17/ntof_cosmics/results/y_orientation/ac149.parquet')
print(len(r),r[['tA','tC']].notna().all(axis=1).sum()); print(r.head(3).to_string()); print(r['sub'].unique()[:30])
print(m[m.run=='run_149'].tag.unique()[:30])
m['sub']=m.tag.str.replace('run_149_','',regex=False)
j=r.merge(m[m.run=='run_149'],on=['sub','event_id']); print('joined',len(j))
j=j.dropna(subset=['tA','tC']); j['dt']=j.tA-j.tC
print(j[['sy','dt','eA','eC','trig']].sort_values('sy').to_string())
c=pd.read_parquet('/media/ucla/work/nTof_x17/ac_tof/beamoff_coinc.parquet'); print(len(c)); print(c.describe().T.to_string())
print(open('/media/ucla/work/nTof_x17/ac_tof/beamoff_summary.csv').read())
