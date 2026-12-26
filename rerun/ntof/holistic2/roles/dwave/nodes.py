"""nodes.py -- do window and full fits agree when both ran on the same type of computer?  Node type = first six letters of the host name"""
import re,glob,os,numpy as np,pandas as pd
J=[l.split()[:3] for l in open('condor/jobs1.txt')]; W=[l.split()[:3] for l in open('condor/jobs_wtest.txt')]
def nodes(f):
    o={}
    for b in open(f).read().split('...\n'):
        m=re.match(r'001 \(\d+\.(\d+)\.',b); h=re.search(r'(?:alias=|SlotName: \S*@)(b9\w{3}p?\w*)',b)
        if m and h: o[int(m[1])]=h[1][:5]
    return o
A,B=nodes('condor/dwave.log'),nodes('condor/liveD.log'); K=['event_id','plane','n_strips','n_seed','q_sig5','p0']; R=[]
for i,(r,s,t) in enumerate(J):
    w=glob.glob(f'live_win/**/run_{r}_{s}_{t}_D.candidates.parquet',recursive=True); f=f'live/run_{r}/{s}/D/run_{r}_{s}_{t}_D.candidates.parquet'
    if not w or not os.path.exists(f): continue
    n=pd.read_parquet(w[0]); o=pd.read_parquet(f); o=o[o.event_id.isin(n.event_id)]; k=['event_id','plane','n_strips','p0','w','t0','chi2']
    a=set(map(tuple,n[k].astype(object).values)); b=set(map(tuple,o[k].astype(object).values)); R.append((t,A.get(i),B.get(W.index([r,s,t])),len(o),len(b-a),n.event_id.nunique()==o.event_id.nunique()))
R=pd.DataFrame(R,columns=['tag','node_full','node_window','fits_full','fits_not_identical','same_events']); print(R.to_string(index=False)); R.to_csv('nodes.csv',index=False)
