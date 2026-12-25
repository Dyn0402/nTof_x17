"""pairs1.py -- both tracks of the late (>= 20 ms) same-chamber gated pairs with the best arrival time (weights est_X.npz) -> pairs_t.parquet"""
from common import *; import pandas as pd,numpy as np
from pf import feats,Q
T=pd.read_parquet('trk_late.parquet'); T=T[(T.t_since_flash_ns>20e6)&T.arm.isin(['A','C'])&~T.low_charge.fillna(False).astype(bool)]
T['n']=T.groupby(['run','subrun','event_id','arm'],observed=True).track_id.transform('size'); T=T[T.n==2]
S=pd.read_parquet('feat_AC.parquet'); PH={a:{p:{f:S[(S.arm==a)&S.intime].groupby(p+'ftst')[f].median().to_dict() for f in S.columns if f[0]==p and (f[1:]=='t0' or f[1:2]=='q')} for p in 'XY'} for a in 'AC'}
W={a:np.load(f'est_{a}.npz') for a in 'AC'}; R=[]
for (run,sub),q in T.groupby(['run','subrun'],observed=True):
    for a in 'AC':
        w=q[q.arm==a]
        for tag in w.tag.unique():
            u=w[w.tag==tag]; f=f'/media/ucla/work/ntof_pass2/stage2/{run}/{sub}/{a}/{run}_{sub}_{tag}_{a}.candidates.parquet'
            c=pd.read_parquet(f,columns=['event_id','plane','t0','q_profile','track_id','ftst'],filters=[('event_id','in',u.event_id.tolist())]); c=c[c.q_profile.notna()&(c.track_id>=0)]
            if not len(c): continue
            P=np.vstack([np.resize(np.r_[np.asarray(p,float),np.zeros(20)],20) if len(p)<20 else np.asarray(p,float)[:20] for p in c.q_profile]); F=np.c_[c.t0.values,feats(c.t0.values,P)]
            c=c[['event_id','plane','track_id','ftst']].copy(); n=['t0']+[f'q{int(v*100)}' for v in Q]
            for k,v in enumerate(n): c[v]=F[:,k]
            z={}
            for p in 'XY':
                x=c[c.plane==p.lower()].drop_duplicates(['event_id','track_id']).copy()
                for v in n: x[v]=x[v]-x.ftst.map(PH[a][p][p+v])
                z[p]=x.set_index(['event_id','track_id'])[n].add_prefix(p)
            x=z['X'].join(z['Y'],how='inner'); X=np.clip(x[list(W[a]['F'])].values-W[a]['med'],-600,600); x['tb']=X@W[a]['w']; x['tc']=(x.Xq50+x.Yq50)/2
            R.append(u.merge(x[['tb','tc']],left_on=['event_id','track_id'],right_index=True))
R=pd.concat(R); R.to_parquet('pairs_t.parquet'); print(len(T),len(R))
