"""early.py -- table of A/C tracks 8-76 ms (own-arm trigger or only B/D trigger), runs >= 84, r5 -> early_tracks.parquet; triggers of B/D alone by run, class, fine time -> early_silent.parquet; runs of class"""
from sept26_prelim_analysis import pass1_tracks as p1; import pyarrow.dataset as ds,pyarrow.parquet as pq,pandas as pd,numpy as np,os
H=os.path.dirname(os.path.abspath(__file__))+'/'; C=['tag','event_id','bunch','arm','gated','angle_calibrated','point_like','f_min','t_arr_ns','t_since_flash_ns','x_local','y_local','tanx','tany','q_total','intensity_e10']+[f'trig_{a}' for a in 'ABCD']; F=[]
for p in p1.files():
    n=int(os.path.basename(p).split('_')[2])
    if n<84: continue
    d=pq.read_table(p,columns=C,filters=[('arm','in',['A','C']),('gated','=',True),('angle_calibrated','=',True),('t_since_flash_ns','>=',7e6),('t_since_flash_ns','<',76e6)]).to_pandas()
    if not len(d): continue
    for a in 'ABCD': d['trig_'+a]=d['trig_'+a].fillna(False).astype(bool)
    own=np.where(d.arm=='A',d.trig_A,d.trig_C); sil=(d.trig_B|d.trig_D)&~d.trig_A&~d.trig_C; d['own']=own; d=d[own|sil].drop(columns=['gated','angle_calibrated']); d['nrun']=n; F.append(d)
d=pd.concat(F,ignore_index=True); d['ms']=d.t_since_flash_ns/1e6; d.to_parquet(H+'early_tracks.parquet'); print(len(d),d.intensity_e10.describe())
f=ds.field('t_since_flash_ns').cast('float64'); names=p1.read_triggers(['run'],filter=(f>=8e6)&(f<8.01e6)); 
c=['run','t_since_flash_ns','intensity_e10']+[f'trig_{a}' for a in 'ABCD']
t=p1.read_triggers(c,filter=(f>=7e6)&(f<76e6)); t=t[t.run.str[4:].astype(int)>=84]
for a in 'ABCD': t['trig_'+a]=t['trig_'+a].fillna(False).astype(bool)
t=t[(t.trig_B|t.trig_D)&~t.trig_A&~t.trig_C]; t['ms']=t.t_since_flash_ns/1e6; t[['run','ms','intensity_e10']].to_parquet(H+'early_silent.parquet'); print(len(t),t.intensity_e10.isna().mean())
