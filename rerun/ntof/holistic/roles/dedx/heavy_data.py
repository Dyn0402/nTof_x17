"""Q4 data: tracks with a charge per length > 5 x the median, against time: what are they?  own = own arm triggered, oth = another arm triggered."""
import pandas as pd,numpy as np
T=pd.read_parquet('trk.parquet',filters=[('arm','in',['A','C'])]); T=T[(T.low_charge!=1)&(T.b_box!=1)]; T['ms']=T.t_since_flash_ns/1e6; T['l']=np.log((T.x_q_sum+T.y_q_sum)/np.sqrt(1+T.tanx**2+T.tany**2))
T['c']=((T.x_local+200)//8).astype(int)*100+((T.y_local+200)//8).astype(int); E=pd.read_csv('gain_env.csv')[['tag','arm','g']]; out=[]
for a in 'AC':
    gm=pd.read_csv(f'gainmap_{a}.csv').set_index('c').iloc[:,0]; T.loc[T.arm==a,'l']-=T.c.map(gm).fillna(0)
T=T.merge(E,on=['tag','arm'],how='left'); T['r']=T.l-T.g.fillna(T.groupby('arm').g.transform('median')); T['h']=np.arcsinh((T.tanx-(T.arm.map({'A':-.02155,'C':-.11083})+T.arm.map({'A':.00392,'C':.00391})*T.x_local))); T['own']=T.coinc_this_arm==1
T.loc[T.cosmic,'ms']=np.nan; T['chi']=np.maximum(T.chi2dof_x,T.chi2dof_y); T['pt']=T.h.abs()<.15
b=[1,2,3,4,5,6,8,10,13,17,25,40,76]; T['b']=pd.cut(T.ms,b)
for own in (True,False):
    g=T[(T.own==own)&(~T.cosmic)].groupby(['arm','b'],observed=True); print('own' if own else 'other/no',g.agg(n=('r','size'),med=('r','median'),f3=('r',lambda x:(x>np.log(3)).mean()),f5=('r',lambda x:(x>np.log(5)).mean()),f10=('r',lambda x:(x>np.log(10)).mean()),nt2=('nt',lambda x:(x>1).mean()),pt=('pt','mean')).round(4).to_string())
H=T[(~T.cosmic)&T.own&(T.nt==1)]
H=H.assign(cl=pd.cut(H.r,[-9,-.7,1.1,1.61,2.3,9],labels=['<0.5','norm','3-5','5-10','>10']),ep=pd.cut(H.ms,[2,8,20,76],labels=['2-8','8-20','20-76']))
print(H.groupby(['arm','ep','cl'],observed=True).agg(n=('r','size'),pt=('pt','mean'),x=('x_local','median'),y=('y_local','median'),nsx=('x_n_strips','median'),nsy=('y_n_strips','median'),uend=('x_q_uend','median'),chi=('chi','median'),lr=('x_q_sum','size'),t0=('x_t0','median'),split=('x_split_child','mean')).round(3).to_string())
C=T[T.cosmic]; print('cosmic',C.groupby('arm').r.agg(['size','median',lambda x:(x-x.median()>np.log(5)).mean()]))
T[(T.r>np.log(5))].drop(columns=['b']).to_parquet('heavy_tracks.parquet')
x=T[(~T.cosmic)&T.own&(T.nt==1)&(T.r>np.log(5))&(T.ms>2)&(T.ms<10)]; print(x.groupby('run').size().sort_values(ascending=False).head(8)); print(x.groupby(['arm','c']).size().sort_values(ascending=False).head(12), len(x))
