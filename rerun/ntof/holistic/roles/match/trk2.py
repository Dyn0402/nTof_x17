from common import *; import pandas as pd,numpy as np
pd.set_option('display.width',220)
T=pd.read_parquet('trk_late.parquet'); T['ms']=T.t_since_flash_ns/1e6; T['far']=T.dca_source_mm>60
q=T[(T.ms>25)&T.arm.isin(['A','C'])&~T.low_charge.fillna(False).astype(bool)&~T.t0_railed.fillna(False).astype(bool)]
ne=q.groupby(['run','subrun','event_id','arm'],observed=True).track_id.transform('size'); s=q[ne==1].copy()
own=np.where(s.arm=='A',s.m_A,s.m_C).astype(bool); s['own']=own; s['old']=np.where(s.arm=='A',s.coinc_A==1,s.coinc_C==1)
print(s.groupby(['arm','far'],observed=True)[['own','old']].mean(),len(s))
x=s[s.own]; print('old flag given new own coincidence',x.groupby('arm',observed=True).old.mean()); y=s[~s.old.astype(bool)&(s.arm=='A')]; print('A: old says no own coincidence:',len(y),'of which new says yes',y.own.mean())
g=s.groupby(['arm','run','subrun'],observed=True).own.agg(['mean','size']).reset_index(); g=g[g['size']>200]
for a in 'AC':
    v=g[g.arm==a]; e=np.sqrt(v['mean']*(1-v['mean'])/v['size']); m=np.average(v['mean'],weights=v['size']); print(a,'own-arm fraction per sub-run mean',m,'min/max',v['mean'].min(),v['mean'].max(),'chi2/n',(((v['mean']-m)/e)**2).sum(),len(v)); print(v.sort_values('mean').head(3))
# shuffled: own flag from the next event with a track of the same sub-run
sh=s.groupby(['run','subrun'],observed=True)[['m_A','m_C']].shift(1); print('shifted by one event:',np.where(s.arm=='A',sh.m_A.fillna(0),sh.m_C.fillna(0)).astype(bool).mean())
# within blocks (bunch): any bunch with >=4 tracks and own-fraction 0?
b=s.groupby(['run','subrun','ntof_run','bunch'],observed=True).own.agg(['sum','size']); b=b[b['size']>0]; p=s.own.mean(); k=b[b['size']>=4]; print('bunches >=4 tracks',len(k),'with own<=25%',(k['sum']/k['size']<=.25).sum(),'expected',sum(((lambda n:__import__("scipy.stats").stats.binom.cdf(np.floor(n*.25),n,p))(k['size'].values))))
# A-C time of flight
z=T[(T.ms>12)&T.m_A&T.m_C].drop_duplicates(['run','subrun','event_id']); d=z.tw_A-z.tw_C; print('A&C both',len(z)); print(np.histogram(d,np.arange(-12,12.1,1)))
