"""cos1.py -- the same pair-time analysis on beam-off cosmics: singles (own chamber, one gated track) and two-track events -> cos_t.parquet"""
from common import *; import pandas as pd,numpy as np,pyarrow.parquet as pq
from pf import feats,Q
r=pd.read_csv(REPO+'/rerun/ntof/ntof_registry.csv'); r=r[(r.rclass=='cosmic')&(r.excluded!=True)][['run','subrun']].drop_duplicates()
S=pd.read_parquet('feat_AC.parquet'); PH={a:{p:{f:S[(S.arm==a)&S.intime].groupby(p+'ftst')[f].median().to_dict() for f in S.columns if f[0]==p and (f[1:]=='t0' or f[1:2]=='q')} for p in 'XY'} for a in 'AC'}
W={a:np.load(f'est_{a}.npz') for a in 'AC'}; R=[]; n=['t0']+[f'q{int(v*100)}' for v in Q]
for run,sub in r.itertuples(index=False):
    run=f'run_{run}'; f=f'/media/ucla/work/ntof_pass2/stage3_vt/tracks_{run}_{sub}.parquet'
    if not os.path.exists(f): continue
    have=pq.read_schema(f).names; cc=[c for c in('tag','event_id','arm','track_id','low_charge','x_local','y_local','q_total','x_split_child','y_split_child') if c in have]
    T=pd.read_parquet(f,columns=cc,filters=[('arm','in',['A','C']),('gated','==',True)]); 
    if 'low_charge' in T: T=T[~T.low_charge.fillna(False).astype(bool)]
    T['n']=T.groupby(['tag','event_id','arm'],observed=True).track_id.transform('size'); T=T[T.n<=2]
    for (tag,a),u in T.groupby(['tag','arm'],observed=True):
        g=f'/media/ucla/work/ntof_pass2/stage2/{run}/{sub}/{a}/{run}_{sub}_{tag}_{a}.candidates.parquet'
        if not os.path.exists(g): continue
        s1=u[u.n==1]; u=pd.concat([s1.iloc[::4],u[u.n==2]])
        c=pd.read_parquet(g,columns=['event_id','plane','t0','q_profile','track_id','ftst'],filters=[('event_id','in',u.event_id.tolist())]); c=c[c.q_profile.notna()&(c.track_id>=0)]
        if not len(c): continue
        P=np.vstack([np.resize(np.r_[np.asarray(p,float),np.zeros(20)],20) if len(p)<20 else np.asarray(p,float)[:20] for p in c.q_profile]); F=np.c_[c.t0.values,feats(c.t0.values,P)]; c=c[['event_id','plane','track_id','ftst']].copy()
        for k,v in enumerate(n): c[v]=F[:,k]
        z={}
        for p in 'XY':
            x=c[c.plane==p.lower()].drop_duplicates(['event_id','track_id']).copy()
            for v in n: x[v]=x[v]-x.ftst.map(PH[a][p][p+v])
            z[p]=x.set_index(['event_id','track_id'])[n].add_prefix(p)
        x=z['X'].join(z['Y'],how='inner'); x['tb']=np.clip(x[list(W[a]['F'])].values-W[a]['med'],-600,600)@W[a]['w']; R.append(u.merge(x[['tb']],left_on=['event_id','track_id'],right_index=True).assign(run=run,subrun=sub))
R=pd.concat(R); R.to_parquet('cos_t.parquet')
sg=lambda x:(np.percentile(x,84)-np.percentile(x,16))/2; E=np.arange(0,601,40); rng=np.random.default_rng(1)
for a in'AC':
    s=R[(R.arm==a)&(R.n==1)].tb.values; print(a,'cosmic singles',len(s),'median',np.median(s),'width',sg(s)); H=np.histogram(np.abs(rng.choice(s,400000)-rng.choice(s,400000)),E)[0]/4e5
    q=R[(R.arm==a)&(R.n==2)]; ch=(q.x_split_child.fillna(False).astype(bool)|q.y_split_child.fillna(False).astype(bool)); q=q.assign(ch=ch); g=q.sort_values('track_id').groupby(['run','subrun','tag','event_id'],observed=True); p=g.agg(k=('tb','size'),t1=('tb','first'),t2=('tb','last'),ch=('ch','any')); p=p[(p.k==2)&~p.ch]; d=(p.t1-p.t2).abs(); o=np.histogram(d,E)[0]
    print('cosmic pairs no child',len(p)); print(o); print('expected from singles',(H*len(p)).round(0)); print('fraction >240 ns: pairs',(d>240).mean().round(4),'+-',(((d>240).mean()/len(d))**.5).round(4),' singles template',H[6:].sum().round(4))
