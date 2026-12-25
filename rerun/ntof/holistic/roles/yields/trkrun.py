"""trkrun.py -- per run: DREAM triggers and gated tracks >= 25 ms per live 1e12 protons (live time: trigger/livetime_sub.csv) -> trkrun.csv"""
import sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); import pandas as pd,numpy as np,pyarrow.parquet as pq,glob,re
from sept26_prelim_analysis import pass1_tracks as p1
D='/media/ucla/work/ntof_pass2/holistic/'
L=pd.read_csv(D+'trigger/livetime_sub.csv'); L['f']=L.live_ms/L.ms_total; L=L[(L.lo>=25)&(L.lo<74)]
# true triggers per 1e12 p: sum over (k_live/live_ms)*ms_total
L['true']=np.where(L.live_ms>0,L.k_live/L.live_ms*L.ms_total,0); g=L.groupby(['run','cls','lo']).agg(true=('true','sum'),k=('k_all','sum'),ms=('ms_total','sum'),nb=('nb','sum'),p=('protons','sum')).reset_index()
rec=L.groupby('run').agg(k=('k_all','sum'),true=('true','sum')); pr=L[L.lo==L.lo.min()].groupby('run').agg(p=('protons','sum'),nb=('nb','sum')); R=rec.join(pr)
fs=sorted(glob.glob('/media/ucla/work/ntof_pass2/stage3_vt/tracks_run_*.parquet')); acc={}
for f in fs:
    r=re.search(r'(run_\d+)_',f.split('/')[-1])[1]
    if r not in R.index: continue
    d=pq.read_table(f,columns=['arm','gated','t_since_flash_ns'],filters=[('gated','=',True),('t_since_flash_ns','>=',25e6),('t_since_flash_ns','<',74e6)]).to_pandas()
    for a,n in d.arm.value_counts().items(): acc[(r,a)]=acc.get((r,a),0)+n
for a in 'ABCD': R['trk'+a]=[acc.get((r,a),0) for r in R.index]
R['trig_per_1e12']=R.true/(R.p/1e12); 
for a in 'ABCD': R['tpt'+a]=R['trk'+a]/R.k; R['trk_per_1e12_'+a]=R['tpt'+a]*R.trig_per_1e12
R['n']=[int(x[4:]) for x in R.index]; R=R.sort_values('n'); R.to_csv(D+'yields/trkrun.csv'); print(R[['p','nb','trig_per_1e12']+['tpt'+a for a in 'ABCD']].round(3).to_string())
