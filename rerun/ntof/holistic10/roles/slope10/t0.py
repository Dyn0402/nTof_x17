"""time origin of the second tracks against single trigger tracks (stage 3 t0 per view and sample phase)"""
import pandas as pd,numpy as np; E=pd.read_parquet('ev.parquet'); A=[]
for r,g in E.groupby('run'): d=pd.read_parquet(f'../../stage3_r5/tracks_{r}.parquet',columns=['event_id','tag','arm','x_p0','x_t0','y_t0','x_ftst','y_ftst','t_arr_ns','t_arr_err_ns','x_q_uend','y_q_uend','chi2dof_x','chi2dof_y','x_tan_err','y_tan_err','x_n_strips','y_n_strips','x_n_sig5','y_n_sig5','q_rel','x_cens_frac','y_cens_frac','xy_time_ok','dtc_ns','t0_railed']); A.append(E.loc[g.index].reset_index().merge(d.drop_duplicates(['event_id','tag','arm','x_p0']),on=['event_id','tag','arm','x_p0'],how='left').set_index('index'))
A=pd.concat(A).sort_index(); A.to_parquet('ev2.parquet'); A['cl_']=np.select([A.off,A.good],['off','good'],'mid')
for p in 'xy': 
    m=A[A.kind=='single'].groupby(['arm',p+'_ftst'])[p+'_t0'].median(); A[p+'dt0']=A[p+'_t0']-m.reindex(pd.MultiIndex.from_frame(A[['arm',p+'_ftst']])).to_numpy()
Q=lambda x:'%.0f/%.0f/%.0f'%tuple(np.nanpercentile(x,[16,50,84]))
print(A.groupby(['arm','kind','cl_']).agg(n=('ms','size'),xdt0=('xdt0',Q),ydt0=('ydt0',Q),tarr=('t_arr_ns',Q),xu=('x_q_uend',Q),yu=('y_q_uend',Q),ns=('x_n_strips',Q),nsy=('y_n_strips',Q)).to_string())
print(A.groupby(['arm','kind','cl_'])[['chi2dof_x','chi2dof_y','x_tan_err','y_tan_err','q_rel','x_cens_frac','xy_time_ok','t0_railed']].agg(lambda x:x.astype(float).median() if x.name not in('xy_time_ok','t0_railed') else x.astype(float).mean()).round(3).to_string())
