"""clu.py -- room's Geant4 clusters (1-20 ms, hard or triggered) of he, jn, w20, b4 with weights -> wall/clu.parquet"""
import os,sys,pandas as pd,numpy as np
R='/media/ucla/work/ntof_pass2/holistic3/room/'; os.chdir(R); sys.path.insert(0,R); import ana
O=[]
for s,(D_,sub,pre) in dict(he=('eos/main','condor/main.sub','he_'),jn=('eos/july','condor/july.sub','jn_'),b4=('eos/main','condor/main.sub','b4_'),w20=('eos/wrap','condor/wrap.sub','w20_'),no=('eos/main','condor/main.sub','no_')).items():
    J={t:j for t,j in ana.jobs([sub]).items() if t.startswith(pre) and os.path.exists(f'{D_}/{t}_clu.root')}; n={}
    for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
    for t,j in J.items():
        x=ana.clu(f'{D_}/{t}_clu.root'); x=x[(x.ms>=1.0079)&(x.ms<20.28)&(x.pm>1.5)]; x['w']=ana.npulse(j['lo'],j['hi'])/n[j['lo']]; x['cfg']=s; x['tag']=t; O.append(x)
O=pd.concat(O); O.to_parquet('/media/ucla/work/ntof_pass2/holistic3/second/wall/clu.parquet',index=False); print(len(O),O.groupby('cfg').w.agg(['size','sum']))
