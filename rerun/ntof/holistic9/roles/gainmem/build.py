"""tr.parquet of scout9 -> own compact table with TRUE UTC times. Beam-off: time from event number inside the sub-run (HV log start and end). -> g.parquet"""
import pandas as pd,numpy as np,glob
OFF=7200.
P=pd.concat([pd.read_csv(f,usecols=['unix_ts','intensity_e10']) for f in sorted(glob.glob('../../holistic2/protons/bct/beam_int*.csv'))]).drop_duplicates('unix_ts').sort_values('unix_ts'); P=P[P.intensity_e10>10]; P.to_parquet('pulses.parquet'); T=P.unix_ts.values
H=pd.read_parquet('../../holistic2/tables/cache/hv.parquet',columns=['t','run','subrun']); H['u']=H.t.values.astype('datetime64[ms]').astype(float)/1e3-OFF
S=H.groupby(['run','subrun'],observed=True).u.agg(['min','max'])
t=pd.read_parquet('../scout9/tr.parquet',columns=['run','subrun','tag','arm','event_id','x_local','y_local','tanx','tany','q_total','path_len_mm','t_wall','t_since_flash_ns','intensity_e10','dca_source_mm','point_like','low_charge','trig_A','trig_C','trig_D','x_n_strips','y_n_strips','chi2dof_x','chi2dof_y'])
t=t[t.arm.isin(list('ACD'))]; t['run']=t.run.astype(str).str[4:].astype(int).astype('int16'); t['subrun']=t.subrun.astype(str); t['tag']=t.tag.astype(str)
R=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv',low_memory=False); cos=set(R.tag[(R.rclass=='cosmic')&(R.excluded.astype(str)!='True')])
t['cos']=t.tag.isin(cos); t=t[t.cos|t.t_wall.notna()]
c=t[t.cos]; m=t.groupby(['run','subrun'],observed=True).event_id.max().rename('emax')
c=c.merge(S,left_on=['run','subrun'],right_index=True,how='left').merge(m,left_on=['run','subrun'],right_index=True); 
start=c['min']+np.where(c['max']-c['min']>0,0,0); u=start+(c['max']-c['min'])*c.event_id/c.emax
t['u']=t.t_wall-OFF; t.loc[c.index,'u']=u.values if len(u)==len(c) else np.nan
c=c.assign(u=u.values); 
e=1; t=pd.concat([t[~t.cos],c.drop(columns=['min','max','emax'])],ignore_index=True)
i=np.searchsorted(T,t.u.values,side='right'); t['last']=t.u-T[np.clip(i-1,0,None)]; t['next']=T[np.clip(i,0,len(T)-1)]-t.u
t.loc[i>=len(T),'next']=9e9
t['l']=np.log((t.q_total/t.path_len_mm).astype(float)); t['at']=np.hypot(t.tanx,t.tany)
print(t.groupby(['cos','arm'],observed=True).agg(n=('u','size'),nan=('u',lambda x:x.isna().sum()),last=('last','median'),l=('l','median')))
k=t.cos; print('beam-off tracks with pulse within 90 s',((t['last']<90)|(t['next']<90))[k].mean()); 
q=t[~t.cos]; print('beam tracks since last pulse: q',q['last'].quantile([.01,.5,.9,.99,.999]).tolist())
t.drop(columns=['q_total','t_wall']).to_parquet('g.parquet')
