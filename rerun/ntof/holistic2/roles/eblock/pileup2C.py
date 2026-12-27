"""pileup2.py -- own-wall gated tracks of C, 3.5-5 ms, WITHOUT the pointing cut: dedicated/parasitic against x for near-perpendicular and inclined tracks.  -> pileup2_C.csv"""
import pandas as pd,numpy as np,glob
c=['run','arm','x_local','y_local','tanx','tany','gated','t_since_flash_ns','dca_source_mm','intensity_e10','wall_C']; R=[]
for f in glob.glob('/media/ucla/work/ntof_pass2/stage3_r4/tracks_run_*_stat090_*.parquet'):
    d=pd.read_parquet(f,columns=c,filters=[('gated','==',True),('t_since_flash_ns','>',3.5e6),('t_since_flash_ns','<',5e6),('arm','==','C')]); R.append(d[d.wall_C.fillna(False).astype(bool)&d.intensity_e10.notna()])
d=pd.concat(R); d['ded']=d.intensity_e10>=600; d['flat']=np.where(d.tanx.abs()<.04,'|tanx|<.04','|tanx|>.08'); d=d[(d.tanx.abs()<.04)|(d.tanx.abs()>.08)]
b=pd.cut(d.x_local,[-150,-100,-75,-50,-25,0,25,50,75,100,150]); t=d.groupby(['flat',b,'ded'],observed=True).size().unstack(); t['ded/par']=(t[True]/t[False]).round(2); t['err']=(t['ded/par']*np.sqrt(1/t[True]+1/t[False])).round(2); t.columns=['par','ded','ded/par','err']; print(t.to_string()); t.reset_index().astype({'x_local':str}).to_csv('pileup2_C.csv',index=False)
