"""qscale.py -- charge scale and y/x split of D for the digitiser: medians of x q_sum and y/x of gated coincident tracks of run_145 stat090_0000 in stage3_vt, the table and run used for A and C (control: 1710/1.041 and 1789/1.014)"""
import pandas as pd; P='/media/ucla/work/ntof_pass2/'
for v in ('stage3_vt','stage3_r5'):
    f=P+v+'/tracks_run_145_stat090_0000.parquet'; import pyarrow.parquet as pq; c=[x for x in pq.read_schema(f).names if x in('arm','gated','coinc_this_arm','q_x','q_y','x_q_sum','y_q_sum','t_since_flash_ns','q_rel','q_total')]; d=pd.read_parquet(f,columns=c); print(v,c)
    g=d[d.gated.astype('boolean').fillna(False)&d.coinc_this_arm.astype('boolean').fillna(False)&(d.t_since_flash_ns>26e6)]; X=[q for q in ('x_q_sum','q_x') if q in g][0]; Y=X.replace('x','y') if X[0]=='x' else 'q_y'
    for a,q in g.groupby('arm'): print(a,len(q),'median x %.0f  y/x %.3f'%(q[X].median(),(q[Y]/q[X]).median()))
