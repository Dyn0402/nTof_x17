"""presel.py ARM RUN SUB... -- per sub-run: hot channels (window 8-27), events with a cluster of >= 3 strips whose sum starts (25 %) in window samples 0-5 in x or y -> sel_<run>_<sub>_<arm>.txt; bundle copy with the hot channels censored -> bun/<arm>_<run>_<sub>"""
import glob,sys,json,shutil,os; sys.path.insert(0,'/tmp/fd_repo'); import numpy as np,pandas as pd
from wft.io import FeuReader
from wft import io as wio
from ntof_tracking import wft_beam as wb
arm,run=sys.argv[1:3]; fs=dict(A=(3,4),C=(7,8))[arm]
for sub in sys.argv[3:]:
    S=f'runs/run_{run}/{sub}/'; t=pd.read_parquet(f'times_{run}_{sub}.parquet'); w=set(t.event_id[t.t_ms>4].tolist()); cfg=wb.BeamConfig(KEY='x',RUN=f'run_{run}',SUB_RUN=sub,DET_NAME='mx17_'+arm,MX17_FEU_X=fs[0],MX17_FEU_Y=fs[1],BASE_PATH='runs/',OUT_BASE='/tmp',HITS_DIR='combined_hits_root',conditions={}); pm=wio.strip_position_map(cfg); good={}; hots=[]
    for feu in fs:
        r=[]; no=None
        for fn in sorted(glob.glob(S+f'decoded_root/*_0{feu}.root')):
            R=FeuReader(fn); r+=[(e,W,R.noise) for e,f,W in R.iter_events(w)]
        A=np.stack([(W.max(1)>6*n)&(W.max(1)>35) for _,W,n in r]); occ=A.mean(0); hot=occ>max(.04,4*np.median(occ)); hots.append(np.where(hot)[0].tolist()); pos=pm[feu]
        for (e,W,n),h in zip(r,A):
            c=np.where(h&~hot&np.isfinite(pos))[0]
            if not 3<=len(c)<90: continue
            c=c[np.argsort(pos[c])]
            for g in np.split(c,np.where(np.diff(pos[c])>2.5)[0]+1):
                if len(g)<3: continue
                X=np.convolve(W[g].sum(0),[.25,.5,.25],'same'); on=(X>.25*X.max()).argmax()
                if on<=5 and (X[:5].mean()<X.max()*.9): good[e]=good.get(e,0)|(1 if feu==fs[0] else 2)
    np.savetxt(f'sel_{run}_{sub}_{arm}.txt',sorted(e for e,v in good.items() if v==3),fmt='%d'); d=f'bun/{arm}_{run}_{sub}'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(f'/media/ucla/work/ntof_pass1/bundles/pf/{arm}_E1_beam',d); b=json.load(open(d+'/bundle.json'))
    for v,h in zip('xy',hots):
        q=set(b['dead'].get(v,[])); q=q-set(range(448,512)) if (arm=='A' and v=='x') else q; b['dead'][v]=sorted(q|set(h))
    json.dump(b,open(d+'/bundle.json','w')); print(arm,run,sub,'late',len(w),'hot',[len(h) for h in hots],'selected',len(good),'both views',sum(v==3 for v in good.values()),flush=True)
