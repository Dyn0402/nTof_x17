"""Charge of non-pointing late tracks (|h| > 0.3) against pointing ones at the same |tanx| and x region; cosmics in the same variables."""
import pandas as pd,numpy as np
T=pd.read_parquet('trk.parquet',columns=['arm','tag','x_local','y_local','tanx','tany','x_q_sum','y_q_sum','t_since_flash_ns','coinc_this_arm','cosmic','nt','low_charge','b_box'],filters=[('arm','in',['A','C']),('nt','==',1)]); T=T[(T.low_charge!=1)&(T.b_box!=1)]; T=T[T.cosmic|((T.t_since_flash_ns>25e6)&(T.coinc_this_arm==1))]
T['l']=np.log((T.x_q_sum+T.y_q_sum)/np.sqrt(1+T.tanx**2+T.tany**2)); T['c']=((T.x_local+200)//8).astype(int)*100+((T.y_local+200)//8).astype(int); E=pd.read_csv('gain_env.csv')[['tag','arm','g']]; E['arm']=E.arm.str[0]; E=E.drop_duplicates(['tag','arm']); T=T.merge(E,on=['tag','arm'],how='inner'); T['h']=T.tanx-(T.arm.map({'A':-.02155,'C':-.11083})+T.arm.map({'A':.00392,'C':.00391})*T.x_local)
for a in 'AC':
    gm=pd.read_csv(f'gainmap_{a}.csv').set_index('c').iloc[:,0]; d=T[T.arm==a]; d=d.assign(r=d.l-d.g-d.c.map(gm).fillna(0)); d['at']=pd.cut(np.hypot(d.tanx,d.tany),[0,.1,.2,.3,.4,.5,.7]); d['k']=np.where(d.cosmic,'cosmic',np.where(d.h.abs()<.15,'point',np.where(d.h.abs()>.3,'far','mid')))
    print(a,'\n',d.pivot_table(index='at',columns='k',values='r',aggfunc=['median','size'],observed=True).round(3).to_string()); print(d.groupby('k').r.quantile([.16,.5,.84]).unstack().round(3))
