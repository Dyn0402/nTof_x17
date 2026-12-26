"""gainf.py -- test (4): is the corrected charge flat, and does the share of point-like tracks depend on anything; late = 26-74 ms, own trigger (trig_this_arm), hv_ok, gated, runs >= 84"""
from cm import *; import pandas as pd,numpy as np,pyarrow.dataset as ds
C=['tag','event_id','arm','track_id','x_local','y_local','tanx','tany','x_q_sum','y_q_sum','t_since_flash_ns','t_wall','gated','low_charge','trig_this_arm','q_rel','ln_gain','gain_src','x_f','y_f','f_min','point_like','corner_fake','dca_source_mm','t_arr_ns','chi2_ex','intensity_e10']
R=[]
for f in sorted(glob.glob('cache/acd/run_*stat*.parquet')):
    k=os.path.basename(f)[:-8]; d=pd.read_parquet(f,columns=C); d=d[d.gated&d.trig_this_arm&d.t_since_flash_ns.between(8e6,74e6)].copy(); d['run']=int(k.split('_')[1]); d['nt']=d.groupby(['event_id','arm'],observed=True).track_id.transform('size').astype('int8'); R.append(d)
D=pd.concat(R,ignore_index=True); D['arm']=D.arm.astype(str); D['tag']=D.tag.astype(str); D['ms']=(D.t_since_flash_ns/1e6).astype('f4'); D.drop(columns=['gated','trig_this_arm']).to_parquet('cache/own.parquet',index=False); print(len(D))
