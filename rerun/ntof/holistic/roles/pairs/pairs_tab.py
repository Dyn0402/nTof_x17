"""pairs_tab.py -- one row per same-chamber pair (events with exactly two selected tracks): both legs' quantities, leg 1 = smaller distance to the source. -> cache/pairs_{beam,cosmic}.parquet, and singles sample"""
from lib import *; import warnings; warnings.filterwarnings('ignore')
L=['x_local','y_local','tanx','tany','chi2dof_x','chi2dof_y','q_total','x_q_u50','y_q_u50','x_n_strips','y_n_strips','dca_source_mm','dtc_ns','low_charge','x_split_child','y_split_child','x_rescued','y_rescued','x_slope_reliable','y_slope_reliable','pred_sipm_bar','pred_sipm_s_mm','pred_plastic','target_x_mm','target_y_mm','target_z_mm','amp_norm','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_t0','y_t0','x_n_sig5','y_n_sig5','track_id','xy_time_ok','xy_balance_ok','x_ftst']
EV=['ms','run','sub','event_id','arm','bunch','n_coinc_arms','no_stage1_class']+[f'{k}_{a}' for k in('coinc','wall','plastic') for a in 'ABCD']
for name,kw in (("beam",dict(lo=5.)),('cosmic',dict(cosmic=True))):
    d=load(L+[c for c in EV if c not in('ms','sub')],arms='ABCD',**kw); d['ek']=d.ev*4+d.arm.map(dict(zip('ABCD',range(4)))).astype('int64'); d['n']=d.groupby('ek').ek.transform('size')
    s=d[d.n==1]; s.sample(min(len(s),600000),random_state=1).drop(columns=['tag','subrun']).to_parquet(f'cache/singles_{name}.parquet')
    d.drop_duplicates('ek')[['ek','ev','arm','ms','run','sub','n']].to_parquet(f'cache/counts_{name}.parquet')
    p=d[d.n==2].copy(); p['t0']=(p.x_t0+p.y_t0)/2; p=p.sort_values(['ek','dca_source_mm']); g=p.groupby('ek'); a,b=g.nth(0).set_index('ek'),g.nth(1).set_index('ek')
    q=a[['ev']+EV].join(a[L+['t0']].add_suffix('1')).join(b[L+['t0']].add_suffix('2')); q['sep']=np.maximum(abs(q.x_local1-q.x_local2),abs(q.y_local1-q.y_local2)); q.to_parquet(f'cache/pairs_{name}.parquet'); print(name,len(q),len(d))
