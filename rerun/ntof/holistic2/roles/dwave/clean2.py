"""clean2.py -- cut for live_cm tracks: x and y charge agree and windows are not unphysically wide.  Chosen on EVEN acquisitions, quoted on ODD.  -> clean2.csv"""
import numpy as np,pandas as pd
T=pd.read_parquet('ev_tracks.parquet').reset_index(drop=True); T['odd']=T.tag.str[-3:].astype(int)%2==1; T['qr']=np.log(T.x_q_sum/T.y_q_sum)+.07; T['mn']=np.maximum(T.x_n_strips,T.y_n_strips); T['pt']=T.wall&(T.dca<40)
A=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trk_A.parquet',columns=['tag','ms','gated','dca_source_mm','wall_A'],filters=[('gated','==',True),('tag','in',list(T.tag.unique()))]); A=A[A.wall_A&(A.dca_source_mm<40)]; A['odd']=A.tag.str[-3:].astype(int)%2==1
B=((5,8),(8,12),(12,16),(16,18),(18,20),(20,22),(22,24),(24,26),(26,30),(30,76)); base=T.ampn>=.25; r=[]
R={'pass2 amp':(T['mode']=='pass2')&base,'live amp':(T['mode']=='live')&base}
for q in (1.2,.8,.5):
    for n in (60,40): R[f'live amp |lnq|<{q} n<={n}']=R['live amp']&(T.qr.abs()<q)&(T.mn<=n)
R['pass2 same cut']=R['pass2 amp']&(T.qr.abs()<.8)&(T.mn<=40)
for odd in (False,True):
    print('ODD' if odd else 'EVEN')
    for n,m in R.items():
        s=[]
        for lo,hi in B:
            k=T[m&(T.odd==odd)&(T.ms>=lo)&(T.ms<hi)]; a=((A.odd==odd)&(A.ms>=lo)&(A.ms<hi)).sum(); s.append(f'{len(k):5d} {1-k.wall.mean():.2f} {k.pt.sum():4d} {k.pt.sum()/a:.2f}'); r.append(dict(half='odd' if odd else 'even',cut=n,lo=lo,hi=hi,tracks=len(k),no_wall=1-k.wall.mean(),pointing=k.pt.sum(),DA=k.pt.sum()/a))
        print(f'{n:28s}',' | '.join(s))
pd.DataFrame(r).to_csv('clean2.csv',index=False)
