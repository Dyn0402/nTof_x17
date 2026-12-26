"""clean.py -- what are the tracks without a wall signal that live_cm leaves at 8-24 ms?  Features on EVEN acquisitions"""
import numpy as np,pandas as pd
T=pd.read_parquet('ev_tracks.parquet'); T['odd']=T.tag.str[-3:].astype(int)%2==1; L=T[(T['mode']=='live')&~T.odd&(T.ampn>=.25)].copy()
L['mch']=np.maximum(L.chi2dof_x,L.chi2dof_y); L['minq']=np.minimum(L.x_q_sum,L.y_q_sum); L['maxn']=np.maximum(L.x_n_strips,L.y_n_strips); L['minn']=np.minimum(L.x_n_strips,L.y_n_strips); L['qr']=np.log(L.x_q_sum/L.y_q_sum); L['ncand']=L.n_cand_x+L.n_cand_y; L['dt']=(L.x_t0-L.y_t0).abs()
F=['chi2dof_x','chi2dof_y','x_q_sum','y_q_sum','x_n_strips','y_n_strips','qr','n_cand_x','n_cand_y','dt','ampn','x_isochronous','y_isochronous','x_slope_reliable','drift_len_mm','x_rank','y_rank','dca']
for n,m in (('8-20 no wall',L.ms.between(8,20)&~L.wall),('8-20 wall+pt',L.ms.between(8,20)&L.wall&(L.dca<40)),('20-24 no wall',L.ms.between(20,24)&~L.wall),('20-24 wall+pt',L.ms.between(20,24)&L.wall&(L.dca<40)),('late wall+pt',(L.ms>30)&L.wall&(L.dca<40))):
    print(n,m.sum()); print(L.loc[m,F].astype(float).quantile([.1,.5,.9]).round(2).to_string())
m=L.ms.between(8,24)&~L.wall
print(L[m].assign(x=(L.x_local//10)*10,y=(L.y_local//10)*10,r=L.run)[['r','x','y']].value_counts().head(12)); print('xlocal',np.histogram(L[m].x_local,20)); print(np.histogram(L[m].y_local,20))
