"""cache.py ARM -- all beam-off cosmic clean events of one chamber in one table (both views, column sums kept). Output foil/cos_ARM.npz"""
import sys,numpy as np,pandas as pd
from pathlib import Path
W=Path('/media/ucla/work'); arm=sys.argv[1]
vt=pd.read_parquet(W/'ntof_pass1/vt/vt_smooth.parquet'); vt=vt[(vt.arm==arm)&(vt.trigger=='cosmic')]
out={}; nf=0
F=['tan_pass','nsig','ncl','cen','rms','q','smax','sat','ftst','t0','T','a','b','chi2dof','S']
for r in vt.itertuples():
    f=W/f'ntof_pass1/vt_npz/run_{r.run}/{r.subrun}/vt_run_{r.run}_{r.subrun}_{r.tag}_{arm}.npz'
    if not f.exists(): continue
    z=np.load(f); n=len(z['eid'])
    if not n: continue
    nf+=1
    d={f'{p}_{k}':z[f'{p}_{k}'].astype(np.float32) for p in 'xy' for k in F}
    d.update(eid=z['eid'],run=np.full(n,r.run),v_fit=np.full(n,r.v_fit),v_bundle=np.full(n,r.v_bundle),tm=np.full(n,pd.Timestamp(r.tm).value/1e9))
    d['sub']=np.full(n,f'{r.subrun}|{r.tag}')
    for k,v in d.items(): out.setdefault(k,[]).append(v)
out={k:np.concatenate(v) for k,v in out.items()}
np.savez(W/f'ntof_pass2/gaps/team/foil/cos_{arm}.npz',**out)
R=pd.DataFrame(dict(run=out['run'],tm=pd.to_datetime(out['tm'],unit='s'),v=out['v_fit'])).groupby('run').agg(n=('v','size'),t0=('tm','min'),t1=('tm','max'),v=('v','mean'))
print(arm,len(vt),nf,len(out['eid'])); print(R.to_string())
