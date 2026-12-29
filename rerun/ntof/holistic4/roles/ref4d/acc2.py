import numpy as np,pandas as pd
S='../pairs2/sim/'; k='x17t_1'; N=60000
A=pd.read_parquet(S+k+'_arms.parquet'); T=pd.read_parquet(S+k+'_tracks.parquet'); g=A[['g0','g1','g2','g3']].max(axis=1); A['trig']=(g>.285)&(A[['pL','pR']].max(axis=1)>2.4); A['wall']=g>.1
T=T[(T.w_hi-T.w_lo>=20)&(T.tu.abs()<.5)&(T.tv.abs()<.5)].merge(A[['event','arm','trig','wall']],on=['event','arm']).sort_values('ke').groupby(['event','arm']).tail(1)
j=T.merge(T,on='event',suffixes=('1','2')); j=j[j.arm1<j.arm2]; print('two-arm track pairs per 1000',1e3*len(j)/N,'with trigger+wall',1e3*((j.trig1&j.wall2)|(j.trig2&j.wall1)).sum()/N,'events',j.event.nunique())
