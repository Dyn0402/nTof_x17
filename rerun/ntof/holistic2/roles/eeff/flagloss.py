"""which stage-3 quality cut removes pointing tracks at own wall, in time, against time (tracks gated_precut)"""
from lib import *
C=['gated','low_charge','censored_window','t0_railed','xy_time_ok','xy_balance_ok','hv_ok','in_acceptance','point_like']
L=[]
for s in SUBS[::3]:
    if RUN[s]<84: continue
    t=pd.read_parquet(f'cache/t/{s}.parquet',columns=['ev','ded','trig_A','trig_C']); k=pd.read_parquet(f'cache/k/{s}.parquet',columns=['ev','arm','ms','dca_source_mm','t_arr_ns','trig_this_arm']+C); k=k[k.trig_this_arm&(k.arm!='D')&(k.dca_source_mm<40)&(k.t_arr_ns.abs()<150)].merge(t[['ev','ded']],on='ev'); L.append(k)
d=pd.concat(L); d['j']=pd.cut(d.ms,[1,2,3,4,5,6,7,8,10,12,16,25,40,76]); print(d.assign(xt=~d.xy_time_ok,xb=~d.xy_balance_ok).groupby(['arm','ded','j'],observed=True)[['gated','low_charge','censored_window','t0_railed','xt','xb']].mean().round(3).assign(n=d.groupby(['arm','ded','j'],observed=True).size()).to_string())
