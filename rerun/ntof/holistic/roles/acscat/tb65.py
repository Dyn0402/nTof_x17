"""tb65.py -- arrival time (match tb) of the track in the arm WITHOUT wall and plastic, for the A-C events with one silent arm; the same for all silent-arm tracks of triggers in the opposite and the adjacent arms."""
import numpy as np,pandas as pd; pd.set_option('display.width',250)
R=pd.concat([pd.read_parquet('../pairs/r2/own_rand.parquet'),pd.read_parquet('../pairs/r2/rand_tracks.parquet')]); R['arm']=R.arm.astype(str); R=R.drop_duplicates(['ev','arm','track_id']); J=pd.read_parquet('ac.parquet')
one=J[J.WA!=J.WC].copy(); one['K']=np.where(one.WA,'C','A'); one['tid']=np.where(one.WA,one.track_id2,one.track_id1); one=one.merge(R[['ev','arm','track_id','tb','a']],left_on=['ev','K','tid'],right_on=['ev','arm','track_id'],how='left'); print('one-wall events',len(one),'with tb',one.tb.notna().sum())
E=[-620,-240,-120,0,120,240,360,480,620]
print('bins',E)
for c in('sig109-150','sig150-160','sig160-180','sideband'):
    for w in('8-12','12-25','25-76'):
        q=one[(one.cls==c)&(one.win==w)]; print(c,w,len(q),'no tb',q.tb.isna().sum(),np.histogram(q.tb.dropna(),E)[0])
one.to_parquet('one.parquet')
N=pd.concat([pd.read_csv('../pairs/r2/own_rand_n.csv').assign(w=lambda d:np.where(d.b<2,'8-12','12-25')),pd.read_csv('../pairs/r2/rand_n.csv').assign(w='25-76')]).groupby(['w','K','trg']).n.sum(); R['w']=pd.cut(R.ms,[8,12,25,76],labels=['8-12','12-25','25-76']).astype(str)
print('all silent-arm tracks, per 1e5 triggers and 100 ns')
for (w,K,t),n in N.items(): h=np.histogram(R.tb[(R.w==w)&(R.arm==K)&(R.a==t)],E)[0]; print(w,'track',K,'trigger',t,n,(h/n/np.diff(E)*1e7).round(1))
