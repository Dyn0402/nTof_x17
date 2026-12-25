"""fetch_dec.py PART NPART -- eventId + timestamp of EVERY recorded trigger, one FEU per tag, from decoded_root on EOS -> alltrig/<run>_<sub>.parquet"""
from common import *; import pandas as pd,numpy as np,uproot,time
part,npart=int(sys.argv[1]),int(sys.argv[2])
for i,(run,sub) in enumerate(subruns()):
    if i%npart!=part: continue
    dst=f'{HERE}/alltrig/{run}_{sub}.parquet'
    if os.path.exists(dst): continue
    t0=time.time(); d=f'{EOS}/runs/{run}/{sub}/decoded_root'; l=ls(d) or []
    best={}
    for n,s,_ in sorted(l):
        if not n.endswith('.root'): continue
        tag='_'.join(n.split('datrun_')[1].split('_')[:3]); best.setdefault(tag,n)
    R=[]; got=0
    for tag,n in best.items():
        try:
            x=XF(f'{d}/{n}'); a=uproot.open(x)['nt'].arrays(['eventId','timestamp'],library='np'); got+=x.got
            R.append(pd.DataFrame(dict(eventId=a['eventId'].astype('int64'),ts=a['timestamp'].astype('int64'),tag=tag)))
        except Exception as e: print('FAIL',run,sub,n,repr(e)[:200],flush=True)
    R=pd.concat(R); R['tag']=R.tag.astype('category'); R.to_parquet(dst); print(run,sub,len(best),len(R),got//1000,'kB',round(time.time()-t0,1),'s',flush=True)
