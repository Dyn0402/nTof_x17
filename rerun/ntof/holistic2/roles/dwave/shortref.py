"""shortref.py -- how few events with a working plane are enough for live_cm's reference?  Ref from n late events against the file's normal Ref; and how many D acquisitions are that short"""
import numpy as np,pandas as pd,live_cm,re,inspect
G=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trg.parquet',columns=['run','tag','ms','is_flash'])
G['l']=G.ms>28; q=G.groupby(['run','tag']).agg(n=('ms','size'),late=('l','sum')); print('acquisitions',len(q)); print({k:int((q.late<k).sum()) for k in (5,10,15,20,30,50,100)}); print(q[q.late<30].sort_values('late').head(12).to_string())
src=inspect.getsource(live_cm.Ref).replace('s.nfull<50','s.nfull<5'); ns=dict(np=np,**{k:getattr(live_cm,k) for k in ('CNS','NMIN','N_REF','RATIO','FLOOR','LOW','GRP','NTMPL','NGRP','dnoise')}); exec(src,ns); Ref=ns['Ref']
rng=np.random.default_rng(1)
for feu,p in ((1,'x'),(2,'y')):
    z=np.load(f'/media/ucla/work/ntof_pass1/ana/ringing/cache/run_145_stat090_0000_000_feu{feu}.npz'); A=z['A']; ms=z['ms']; R0=Ref(A[:1500].astype(np.float32)); late=np.flatnonzero(ms>30); test=late[-300:]
    W0=np.stack([R0.correct(A[i])[0] for i in test]); ok=~R0.never
    for n in (8,15,30,60,200):
        o=[]
        for k in range(4):
            i=rng.choice(late[:-300],n,replace=False); R=Ref(A[i].astype(np.float32)); W=np.stack([R.correct(A[j])[0] for j in test]); o.append((np.median(abs(R.ped-R0.ped)[ok]/R0.noise[ok]),np.percentile(abs(R.ped-R0.ped)[ok]/R0.noise[ok],99),np.median(R.noise[ok]/R0.noise[ok]),np.percentile(R.noise[ok]/R0.noise[ok],1),np.percentile(R.noise[ok]/R0.noise[ok],99),((W/R.noise)[:,:,ok].max(1)>5).sum(1).mean()))
        print(p,n,'late events: |dped|/noise med %.2f p99 %.2f | noise ratio med %.2f p1 %.2f p99 %.2f | channels > 5 sigma per event %.2f'%tuple(np.mean(o,0)),'(normal %.2f)'%((W0/R0.noise)[:,:,ok].max(1)>5).sum(1).mean())
