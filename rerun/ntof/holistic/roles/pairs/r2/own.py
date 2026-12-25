"""r2/own.py -- 8-76 ms, events by firing arm (match flags3): tracked events per ms bin with the OWN arm fired, their two-track events with match time (tb), and random tracks in silent arms at 8-25 ms.  -> own_n.csv, own_pairs.parquet, own_rand.parquet, own_rand_n.csv"""

import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs/r2','/media/ucla/work/ntof_pass2/holistic/pairs']
from data_t import *; import pyarrow.parquet as pq
T=load(['track_id','low_charge','q_total','tanx','tany','x_local','y_local','dca_source_mm'],arms='AC',lo=8.,sel=False); T=T[T.gated&T.angle_calibrated&(T.ms<76)]; T['run']=T.run.astype(str); T['subrun']=T.subrun.astype(str); T['tag']=T.tag.astype(str); T['arm']=T.arm.astype(str)
T['n']=T.groupby(['ev','arm']).ms.transform('size'); T=T.drop(columns=['sub']); G=dict(list(T.groupby(['run','subrun']))); N=[]; R=[]; ON=[]; OP=[]; BE=np.array([8,10,12,14,16,20,25,32,42,55,76.])
for f in sorted(glob.glob(M+'flags3/run_*.parquet')):
    b=os.path.basename(f)[:-8]; run='_'.join(b.split('_')[:2]); sub='_'.join(b.split('_')[2:]); g=G.get((run,sub))
    if g is None: continue
    s=pd.read_parquet(f,columns=['eventId','t_ns','arm','wmv_A','pmv_A','wmv_C','pmv_C']); s=s[s.t_ns.between(8e6,76e6)]; s['b']=np.digitize(s.t_ns/1e6,BE)-1; s['a']=s.arm.astype(str)
    if not s.a.isin(list('ABCD')).any(): s['a']=s.arm.map(dict(zip((0,1,2,3),'ABCD'))).astype(str)
    for K in 'AC':
        w,p=(s[f'{x}mv_{K}'].fillna(0) for x in 'wp'); q=s[s.a.isin(list('ABCD'))&(s.a!=K)&(w<8)&(p<20)]
        q=q[q.t_ns<25e6]
        for (a,bb),c in q.groupby(['a','b']).size().items(): N.append(dict(run=run,sub=sub,K=K,trg=a,b=bb,n=c))
        o=g[g.arm==K].merge(s[s.a==K][['eventId','b']],left_on='event_id',right_on='eventId'); d1=o.drop_duplicates('event_id')
        for (bb,nn),c in d1.groupby(['b','n']).size().items(): ON.append(dict(run=run,sub=sub,K=K,b=bb,ntr=nn,n=c))
        for bb,c in s[s.a==K].groupby('b').size().items(): ON.append(dict(run=run,sub=sub,K=K,b=bb,ntr=-1,n=c))
        for tag,v in o[o.n==2].groupby('tag'):
            z=f'{W2}{run}/{sub}/{K}/{run}_{sub}_{tag}_{K}.candidates.parquet'
            if os.path.exists(z):
                c=pd.read_parquet(z,columns=['event_id','plane','t0','q_profile','track_id','ftst'],filters=[('event_id','in',v.event_id.tolist())]); OP.append(v.merge(tb_of(c,K),on=['event_id','track_id'])) if len(c) else None
        u=g[g.arm==K].merge(q[['eventId','a','b']],left_on='event_id',right_on='eventId')
        for tag,v in u.groupby('tag'):
            z=f'{W2}{run}/{sub}/{K}/{run}_{sub}_{tag}_{K}.candidates.parquet'
            if os.path.exists(z):
                c=pd.read_parquet(z,columns=['event_id','plane','t0','q_profile','track_id','ftst'],filters=[('event_id','in',v.event_id.tolist())]); R.append(v.merge(tb_of(c,K),on=['event_id','track_id'])) if len(c) else None
pd.DataFrame(N).to_csv('r2/own_rand_n.csv',index=False); R=pd.concat(R); R.to_parquet('r2/own_rand.parquet'); N=pd.DataFrame(N); print(len(R)); pd.DataFrame(ON).to_csv('r2/own_n.csv',index=False); pd.concat(OP).to_parquet('r2/own_pairs.parquet'); print(pd.DataFrame(ON).groupby(['K','b','ntr']).n.sum().unstack())
