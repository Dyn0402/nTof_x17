"""r2/rand.py -- independent rate of random tracks: gated tracks in chamber K (A or C) in late (25-75 ms) triggers of ANOTHER arm (match's re-timed flags3) with no wall and no plastic pulse in arm K, with match's time tb.
Flat part of tb = random tracks per trigger and ns.  -> r2/rand_tracks.parquet, r2/rand_n.csv"""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/pairs/r2','/media/ucla/work/ntof_pass2/holistic/pairs']
from data_t import *; import pyarrow.parquet as pq
T=load(['track_id','low_charge','q_total','tanx','tany','x_local','y_local','dca_source_mm'],arms='AC',lo=25.,sel=False); T=T[T.gated&T.angle_calibrated&(T.ms<75)]; T['run']=T.run.astype(str); T['subrun']=T.subrun.astype(str); T['tag']=T.tag.astype(str); T['arm']=T.arm.astype(str)
T['n']=T.groupby(['ev','arm']).ms.transform('size'); T=T.drop(columns=['sub']); G=dict(list(T.groupby(['run','subrun']))); N=[]; R=[]
for f in sorted(glob.glob(M+'flags3/run_*.parquet')):
    b=os.path.basename(f)[:-8]; run='_'.join(b.split('_')[:2]); sub='_'.join(b.split('_')[2:]); g=G.get((run,sub))
    if g is None: continue
    s=pd.read_parquet(f,columns=['eventId','t_ns','arm','wmv_A','pmv_A','wmv_C','pmv_C']); s=s[s.t_ns.between(25e6,75e6)]; s['a']=s.arm.astype(str)
    if not s.a.isin(list('ABCD')).any(): s['a']=s.arm.map(dict(zip((0,1,2,3),'ABCD'))).astype(str)
    for K in 'AC':
        w,p=(s[f'{x}mv_{K}'].fillna(0) for x in 'wp'); q=s[s.a.isin(list('ABCD'))&(s.a!=K)&(w<8)&(p<20)]
        for a,c in q.groupby('a').size().items(): N.append(dict(run=run,sub=sub,K=K,trg=a,n=c))
        u=g[g.arm==K].merge(q[['eventId','a']],left_on='event_id',right_on='eventId')
        for tag,v in u.groupby('tag'):
            z=f'{W2}{run}/{sub}/{K}/{run}_{sub}_{tag}_{K}.candidates.parquet'
            if os.path.exists(z):
                c=pd.read_parquet(z,columns=['event_id','plane','t0','q_profile','track_id','ftst'],filters=[('event_id','in',v.event_id.tolist())]); R.append(v.merge(tb_of(c,K),on=['event_id','track_id'])) if len(c) else None
pd.DataFrame(N).to_csv('r2/rand_n.csv',index=False); R=pd.concat(R); R.to_parquet('r2/rand_tracks.parquet'); N=pd.DataFrame(N); print(N.groupby(['K','trg']).n.sum()); print(len(R))
