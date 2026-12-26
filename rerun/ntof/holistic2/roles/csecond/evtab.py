"""evtab.py -- late (25-76 ms) tracked events with the own arm fired: one row per event with the strongest track and the own arm's scintillator data -> ev_{A,C}.parquet. Same selection as pairs/r2/own.py."""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/pairs'); from lib import *; import glob
O='/media/ucla/work/ntof_pass2/holistic2/csecond/'; M='/media/ucla/work/ntof_pass2/holistic/match/flags3/'
for K in 'AC':
    T=load(['track_id','q_total','tanx','tany','x_local','y_local','dca_source_mm','chi2dof_x','chi2dof_y','x_q_sum','y_q_sum','x_n_strips','y_n_strips','x_ftst'],arms=K,lo=25.,sel=False); T=T[T.gated&T.angle_calibrated&(T.ms<76)].drop(columns=['gated','angle_calibrated','t_since_flash_ns','arm'])
    T['n']=T.groupby('ev').ms.transform('size'); T=T.sort_values('q_total',ascending=False).drop_duplicates('ev'); R=[]
    for c in ('run','subrun','tag'): T[c]=T[c].astype(str)
    for (r,s),g in T.groupby(['run','subrun']):
        f=M+f'{r}_{s}.parquet'
        if not os.path.exists(f): continue
        q=pd.read_parquet(f,columns=['eventId','arm']+[f'{v}_{K}' for v in ('wmv','tw','wg','wboth','pmv','tp','pb')]); q.columns=[c.replace('_'+K,'') for c in q]; q=q[q.arm.astype(str).isin([K,str('ABCD'.index(K))])].drop(columns='arm'); R.append(g.merge(q,left_on='event_id',right_on='eventId').drop(columns='eventId'))
    R=pd.concat(R,ignore_index=True); 
    for c in ('run','subrun','tag'): R[c]=R[c].astype('category')
    R.to_parquet(O+f'ev_{K}.parquet'); print(K,len(R),R.n.value_counts().to_dict(),R[['wg','wboth','pb']].apply(lambda x:x.value_counts().to_dict()).to_dict(),flush=True)
