#!/usr/bin/env python3
"""pool all beam-off clean columns of A, C, D -> out/pool_<arm>.npz (ncl kept, no cluster cut; positions x=199.29-x_cen, y as y_cen)."""
import numpy as np,pandas as pd
from pathlib import Path
W=Path('/media/ucla/work'); vt=pd.read_parquet(W/'ntof_pass1/vt/vt_smooth.parquet')
for arm in 'ACD':
    v=vt[(vt.arm==arm)&(vt.trigger=='cosmic')]; o={}
    for r in v.itertuples():
        f=W/f'ntof_pass1/vt_npz/run_{r.run}/{r.subrun}/vt_run_{r.run}_{r.subrun}_{r.tag}_{arm}.npz'
        if not f.exists(): continue
        z=np.load(f); n=len(z['eid'])
        if not n: continue
        d={k:z[k] for k in z.files if k!='meta'}; d['run']=np.full(n,r.run); d['tm']=np.full(n,pd.Timestamp(r.tm).value); d['vfit']=np.full(n,r.v_fit); d['vb']=np.full(n,r.v_bundle)
        for k in d: o.setdefault(k,[]).append(d[k])
    o={k:np.concatenate(x) for k,x in o.items()}; np.savez(f'out/pool_{arm}.npz',**o); print(arm,len(o['eid']),np.unique(o['run'],return_counts=True))
    for p in 'xy':
        g=(o[p+'_nsig']>=5)&~o[p+'_sat'].astype(bool); print(p,'pass',np.mean(g&(o[p+'_ncl']==1)),'sat',o[p+'_sat'].mean(),'nsig<5',(o[p+'_nsig']<5).mean(),'ncl>1',(o[p+'_ncl']>1).mean(),'smax med',np.median(o[p+'_smax'][g]),'q',np.median(o[p+'_q'][g]))
