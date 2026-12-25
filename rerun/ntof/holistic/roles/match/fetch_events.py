"""fetch_events.py PART NPART -- events + bunches trees and JSON sidecars of every slim, from EOS, into slimev/"""
import sys, os, json, numpy as np, pandas as pd
from common import *
import uproot
part,npart=int(sys.argv[1]),int(sys.argv[2]); D=HERE+'/slimev/'
for i,(run,sub) in enumerate(subruns()):
    if i%npart!=part: continue
    dst=f'{D}{run}_{sub}.done'
    if os.path.exists(dst): continue
    d=f'{EOS}/runs/{run}/{sub}/ntof_hits'; l=ls(d) or []
    ns=[n for n,_,_ in l]; got=0
    for n in ns:
        if n.endswith('.json'):
            open(f'{D}{run}_{sub}__{n}','wb').write(XF(f'{d}/{n}').read())
        elif n.endswith('.root') and n.startswith('ntof_hits_'):
            x=XF(f'{d}/{n}'); f=uproot.open(x); nt=n[:-5].split('_')[-1]
            for t in ('events','bunches'):
                a=f[t].arrays(library='np'); pd.DataFrame({k:v for k,v in a.items()}).to_parquet(f'{D}{run}_{sub}_{nt}_{t}.parquet')
            got+=x.got
    open(dst,'w').write('\n'.join(ns)); print(run,sub,ns,got//1000,'kB',flush=True)
