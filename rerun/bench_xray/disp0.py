import sys,numpy as np,pandas as pd,os
sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17','/home/dylan/PycharmProjects/nTof_x17/mx_june_cosmic_qa']
from qa_config import get_config; from wft.io import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c=get_config('sat_det3'); pm=strip_position_map(c); F=[subrun_files(c.BASE_PATH,c.RUN,c.SUB_RUN,f)[0] for f in (c.MX17_FEU_X,c.MX17_FEU_Y)]; R=[FeuReader(f) for f in F]
d=pd.read_parquet('/media/ucla/work/nTof_x17/bench_xray/clusters_A1.parquet'); d=d[d.file==F[0][-11:-8]]
ids=[int(i) for i in sys.argv[2].split(',')] if len(sys.argv)>2 else sorted(d.event_id.unique())[1000:1012]
fig,ax=plt.subplots(6,4,figsize=(20,24)); A=ax.reshape(-1,2)
for k,(r,f) in enumerate(zip(R,(c.MX17_FEU_X,c.MX17_FEU_Y))):
    o=np.argsort(pm[f]); o=o[np.isfinite(pm[f][o])]
    for e,ft,W in r.iter_events(set(ids)):
        a=A[ids.index(e),k]; a.imshow(np.arcsinh(W[o].T/20),aspect='auto',origin='lower',cmap='RdBu_r',vmin=-6,vmax=6); a.set_title(f'{e} {"xy"[k]}')
fig.tight_layout(); fig.savefig(sys.argv[1],dpi=55)
