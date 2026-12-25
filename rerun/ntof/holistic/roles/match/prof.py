"""prof.py -- charge-profile time features (absolute column edges) for the tagged tracks of tag_AC.parquet, from the stage-2 candidates -> feat_AC.parquet"""
from common import *; import pandas as pd,numpy as np
D=pd.read_parquet('tag_AC.parquet'); I=D[D.intime]; keep=set(sorted({(r,s) for r,s in zip(D.run,D.subrun)})); R=[]
Q=(.05,.1,.25,.5,.75,.9,.95)
def feats(t0,P):
    c=np.cumsum(np.clip(P,0,None),1); tot=c[:,-1:]; c=c/np.maximum(tot,1e-9); c=np.c_[np.zeros(len(c)),c]; o=np.empty((len(P),len(Q)))
    for k,q in enumerate(Q):
        j=(c>=q).argmax(1); j=np.maximum(j,1); a=c[np.arange(len(c)),j-1]; b=c[np.arange(len(c)),j]; o[:,k]=60*(j-1+(q-a)/np.maximum(b-a,1e-9))
    return o+t0[:,None]
for (run,sub),q in D.groupby(['run','subrun'],observed=True):
    for a in'AC':
        w=q[q.arm==a]
        if not len(w): continue
        L=[]
        for tag in w.tag.unique():
            f=f'/media/ucla/work/ntof_pass2/stage2/{run}/{sub}/{a}/{run}_{sub}_{tag}_{a}.candidates.parquet'
            if not os.path.exists(f): continue
            c=pd.read_parquet(f,columns=['event_id','plane','t0','q_profile','track_id','ftst','q_sum'],filters=[('event_id','in',w.event_id[w.tag==tag].tolist()),('track_id','==',0)]); L.append(c)
        if not L: continue
        c=pd.concat(L); c=c[c.q_profile.notna()]
        P=np.vstack([np.resize(np.r_[np.asarray(p,float),np.zeros(20)],20) if len(p)<20 else np.asarray(p,float)[:20] for p in c.q_profile]); F=feats(c.t0.values,P)
        c=c[['event_id','plane','ftst','t0']].copy()
        for k,v in enumerate(Q): c[f'q{int(v*100)}']=F[:,k]
        x=c[c.plane=='x'].drop_duplicates('event_id').set_index('event_id').add_prefix('X');y=c[c.plane=='y'].drop_duplicates('event_id').set_index('event_id').add_prefix('Y')
        R.append(w.merge(x.join(y,how='inner'),left_on='event_id',right_index=True))
R=pd.concat(R); R.to_parquet('feat_AC.parquet'); print(len(D),len(R),R.groupby(['arm','intime'],observed=True).size())
