"""Independent check of acscat: width of |dt_old|<150 ns for unrelated tracks, and an estimate of the randoms among the 65 A-C events from their own off-time part."""
import numpy as np,pandas as pd,pyarrow.parquet as pq
H='/media/ucla/work/ntof_pass2/holistic/pairs/'; W='/media/ucla/work/ntof_pass2/holistic/'
R=pd.concat([pd.read_parquet(H+'r2/own_rand.parquet',columns=['ev','arm','track_id','tb','a','ms']),pd.read_parquet(H+'r2/rand_tracks.parquet',columns=['ev','arm','track_id','tb','a','ms'])]).drop_duplicates(['ev','arm','track_id'])
import sys; sys.path.insert(0,H); import lib; T=lib.load(['track_id','x_t0','y_t0'],arms='AC',lo=8.); T['arm']=T.arm.astype(str); T=T[T.ms<76]; T['t0']=(T.x_t0+T.y_t0)/2
R['arm']=R.arm.astype(str); r=R.merge(T[['ev','arm','track_id','t0']],on=['ev','arm','track_id']); rng=np.random.default_rng(1)
for K,X in(('A','C'),('C','A')):
    q=r[(r.arm==K)&(r.a==X)]; s=T.t0[T.arm==X].dropna().to_numpy(); e=np.arange(-240,641,80); w=0; out=[]
    for a,b in zip(e[:-1],e[1:]):
        z=q.t0[(q.tb>=a)&(q.tb<b)].to_numpy(); d=np.abs(z[:,None]-rng.choice(s,200)[None]); p=(d<150).mean() if len(z)>20 else 0; out.append(round(p,2)); w+=p*80
    print('random in',K,'P(tb bins)',out,'width',round(w),'ns')
o=pd.read_parquet(W+'acscat/one.parquet'); J=pd.read_parquet(W+'acscat/ac.parquet'); o=o[o.cls=='sig109-150']; j=J[J.cls=='sig109-150']
print('all',len(j),'both walls',(j.WA&j.WC).sum(),'one',len(o),'with tb',o.tb.notna().sum()); n=(o.tb.between(240,560)).sum(); print('off-time 240-560:',n,'-> flat over -240..600:',round(n*840/320,1),'+-',round(n**.5*840/320,1))
