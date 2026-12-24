import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow as pa
pa.set_cpu_count(2)
D='/media/ucla/work/ntof_pass2/pair5/team/data/'; PRE=('run_79','run_81')
def get(cols,arm='A',which=None):
    """production rows of one arm with >=25 ms etc left to the caller"""
    which=which or ('AC' if arm in 'AC' else 'BD')
    c=list(dict.fromkeys(['run','subrun','event_id','t_since_flash_ns','cosmic']+cols))
    t=pq.read_table(D+f'late_{arm}.parquet',columns=c,filters=[('arm','=',arm)],read_dictionary=[x for x in('run','subrun','tag','event_class','arms_lit') if x in c])
    d=t.to_pandas(); d=d[~d.run.isin(PRE)]; d['ms']=d.t_since_flash_ns/1e6
    d['ev']=(d.run.cat.codes.astype('int64')*1000+d.subrun.cat.codes)*10**9+d.event_id
    return d
