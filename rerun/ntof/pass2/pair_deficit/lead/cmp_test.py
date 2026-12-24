"""New library test (Al cascade + mechanics) against the library of 2026-12-23: triggers per neutron, tracks, second-track fraction r2 (|tan| < 0.5, >= 20 mm), energy of the converting gamma."""
import json,glob,numpy as np,pandas as pd,os,sys
sys.path.insert(0,os.path.expanduser('~/PycharmProjects/nTof_x17'))
from sept26_prelim_analysis import same_chamber_g4 as G
from pathlib import Path
import contextlib,io
def load(p):
    L,C=G.load(Path(p)); L['u']=L.file.astype(str)+'_'+L.event.astype(str); R=[]
    for arm in range(4):
        Ro,t,_=G.frame(L,arm); T=L[(L.arm==arm)&((L.w_max-L.w_min)>=20)&(L.trig_arms>0)].copy(); d=np.c_[T.px0,T.py0,T.pz0]@Ro.T; T['tu'],T['tv']=d[:,0]/d[:,2],d[:,1]/d[:,2]; R.append(T[(T.tu.abs()<.5)&(T.tv.abs()<.5)])
    return pd.concat(R),C
def rep(name,p):
    T,C=load(p); N=C['N.sim']; n=T.groupby(['u','arm']).size(); k=(n>=2).sum(); o=dict(sample=name,N=N,trig=C['trig.events'],trig_per_1e7=C['trig.events']/N*1e7,trig_err=C['trig.events']**.5/N*1e7,tracked_arms_per_trig=len(n)/C['trig.events'],r2=100*k/len(n),r2_err=100*k**.5/len(n),pairs=int(k))
    for c in ('ncapture_wall_al','ncapture_wall_cfrp','ncapture_elsewhere'): o['trig_'+c]=C.get('trig.events.cap.'+c,0)/N*1e7; o['cap_'+c]=C.get('cap.'+c,0)/N*1e7
    g=T.cap.eq('ncapture_wall_al'); nn=T[g].groupby(['u','arm']).size(); o['r2_capsuleAl']=100*(nn>=2).mean(); e=T[~g].groupby(['u','arm']).size(); o['r2_elsewhere']=100*(e>=2).mean() if len(e) else np.nan
    return o
R=[rep(a,b) for a,b in zip(sys.argv[1::2],sys.argv[2::2])]; print(pd.DataFrame(R).set_index('sample').T.round(3).to_string())
