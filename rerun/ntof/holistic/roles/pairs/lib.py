"""lib.py -- loader of the compact track table (build.py); event key and the standard selection."""
import os,sys; os.environ.setdefault('WORK_DATA','/media/ucla/work'); os.environ.setdefault('X17_W_STRIP','35.1'); os.environ.setdefault('X17_G4_W_MESH','35.1')
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import numpy as np,pandas as pd,pyarrow.parquet as pq,pyarrow as pa,pyarrow.dataset as ds; pa.set_cpu_count(2)
H='/media/ucla/work/ntof_pass2/holistic/pairs/'; PRE=['run_79','run_81']; T0MAX=300
def load(cols=(),arms='ACD',lo=12.,cosmic=False,sel=True):
    """sel: gated, both t0 <= 300 ns, angle calibrated (not for B). ev = integer event key, sub = sub-run+tag code"""
    c=list(dict.fromkeys(['tag','run','subrun','event_id','arm','t_since_flash_ns','gated','x_t0','y_t0','angle_calibrated']+list(cols)))
    f=ds.field('arm').isin(list(arms))&(ds.field('cosmic')==cosmic)&(~ds.field('run').isin(PRE))
    if not cosmic: f=f&(ds.field('t_since_flash_ns')>=lo*1e6)
    d=ds.dataset(H+'cache/trk.parquet').to_table(columns=c,filter=f).to_pandas(strings_to_categorical=True)
    if sel: d=d[d.gated&(d.x_t0<=T0MAX)&(d.y_t0<=T0MAX)&(d.angle_calibrated|(d.arm=='B'))]
    d['ms']=d.t_since_flash_ns/1e6; k=(d.run.astype(str)+'|'+d.subrun.astype(str)+'|'+d.tag.astype(str)) if 0 else None
    code=d.tag.cat.codes.astype('int64'); d['sub']=code; d['ev']=code*10**8+d.event_id
    return d.reset_index(drop=True)
