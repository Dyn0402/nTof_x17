"""injan.py -- injected late tracks found again: pass 2 against live_cm_ac.  Found = a gated-quality candidate pair whose angle and position agree with the donor (|dp0| < 2.5 mm, |dtan| < .12) in both views"""
import pandas as pd,numpy as np,sys,os
from accept import Acceptance
out=[]
for a in 'AC':
    if not os.path.exists(f'inj/out/ac_{a}.candidates.parquet') or not os.path.exists(f'inj/out/pass2_{a}.candidates.parquet'): continue
    T=pd.read_parquet(f'inj/truth_{a}.parquet'); 
    for m in ('ac','pass2'):
        c=pd.read_parquet(f'inj/out/{m}_{a}.candidates.parquet')
        if a=='A' and m=='ac': print(list(c.columns))
        vc='plane' if 'plane' in c else 'view'; c=c[c[vc].astype(str).str[-1].isin(['x','y'])]
        for p in 'xy':
            q=c[c[vc].astype(str).str[-1]==p].merge(T[['host',p+'_p0',p+'_tan']],left_on='event_id',right_on='host'); pc=[k for k in ('p0','p0_mm') if k in q][0]; tc=[k for k in ('tan_theta','tan') if k in q][0]
            ok=(abs(q[pc]-q[p+'_p0'])<2.5)&(abs(q[tc]-q[p+'_tan'])<.12); T[f'{m}_{p}']=T.host.isin(q.event_id[ok]); T[f'{m}_{p}_n']=T.host.map(c[c[vc].astype(str).str[-1]==p].groupby('event_id').size()).fillna(0)
        T[m]=T[m+'_x']&T[m+'_y']
    T['arm']=a; out.append(T)
T=pd.concat(out); T['bin']=pd.cut(T.ms,[1,1.5,2.5,3.5,5,7,10,14,80]); T['onworking']=(T.fx>.7)&(T.fy>.7)
g=T.groupby(['arm','ded','bin'],observed=True).agg(n=('host','size'),work=('onworking','mean'),ac=('ac','mean'),pass2=('pass2','mean'),both=('ac',lambda s:0),nac_x=('ac_x_n','mean'),np_x=('pass2_x_n','mean'),nac_y=('ac_y_n','mean'),np_y=('pass2_y_n','mean')).drop(columns='both'); print(g.round(2).to_string())
W=T[T.onworking]; print('tracks with > 70 % of the charge on working strips in both views'); h=W.groupby(['arm','ded','bin'],observed=True).agg(n=('host','size'),ac=('ac','mean'),pass2=('pass2','mean'),only_ac=('ac',lambda s:(s&~W.loc[s.index,'pass2']).sum() if s.index.is_unique else -1)); print(h.round(2).to_string()); T.drop(columns='bin').to_parquet('injan.parquet'); g.round(4).to_csv('injection.csv')
