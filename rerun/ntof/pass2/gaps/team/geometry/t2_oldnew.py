from bdlib import *
T=table(); q=T[T.r==149]
for p,g in (('x','z'),('y','y')):
    k=good(q,p)&(q[f'j{g}'].abs().between(.15,.45)); r=(q[f'{p}_tan_pass']/q[f'j{g}'])[k]; print('new',p,k.sum(),'median tan_pass/j',r.median(),'tan_pass*31/v_t/j',(r*31/q.v_t[k]).median())
O=pd.read_parquet(W/'ntof_pass1/d_b/line_kw/lines_D_v1.parquet'); print(O.columns.tolist()); print(O.groupby(['partner','subrun']).size())
O['sub']=O.subrun; 
B=O[O.partner=='B']; m=T[T.r==149].merge(B,left_on=['subrun','event_id'],right_on=['sub','event_id'],suffixes=('','_o')); print('common',len(m))
c=[x for x in ('x_tan_pass','tanx','true_tanx','jz','y_tan_pass','tany','true_tany','jy','v_t','x_local_o','p0_z','p0_z_d','cx','p0_z_b','miss_mm') if x in m]; print(m[c].head(30).round(3).to_string())
for p,g in (('x','z'),('y','y')):
    k=m[f'true_tan{p}'].abs().between(.15,.45); print(p,k.sum(),'old fit/true',(m[f'tan{p}']/m[f'true_tan{p}'])[k].abs().median(),'new/j',(m[f'{p}_tan_pass']/m[f'j{g}'])[k].abs().median(),'old true/new j',(m[f'true_tan{p}']/m[f'j{g}'])[k].abs().median(),'new fit/old fit',(m[f'{p}_tan_pass']/m[f'tan{p}'])[k].abs().median())
