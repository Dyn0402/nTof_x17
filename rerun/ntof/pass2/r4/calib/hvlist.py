"""hvlist.py -- the exclusion list from the HV log.
rule (A, C, D): drift below 690 V or switched off, or resistive strips more than 10 V from the set value, for 5 s or more; 2 s margin before, 5 s after; intervals less than 60 s apart are joined.
-> cal/hv_exclude.csv (arm, start, stop, ...), cal/b_recharge.csv (B drift recharges), hv_state.csv (every deviation of every chamber, with what was done about it)"""
import pandas as pd,numpy as np
D=pd.read_parquet('cache/hv.parquet').sort_values('t',kind='stable').reset_index(drop=True); s=D.t.astype('datetime64[ns]').astype('int64').to_numpy()/1e9; R=[]
CK=pd.read_csv('cache/clock.csv'); first={}
trg=pd.read_parquet('cache/hvval.parquet')
def runs(bad,gap):
    i=np.flatnonzero(bad); return [] if not len(i) else np.split(i,np.flatnonzero(np.diff(s[i])>gap)+1)
for a in 'ACD':
    dr,rs=D[a+'_dr_vmon'].to_numpy(),D[a+'_rs_vmon'].to_numpy(); m=np.nanmedian(rs); bad=(dr<690)|(D[a+'_dr_power']==0).to_numpy()|(np.abs(rs-m)>10)|(D[a+'_rs_power']==0).to_numpy()
    for q in runs(bad,60):
        if s[q[-1]]-s[q[0]]<4: continue
        R.append(dict(arm=a,start=pd.to_datetime(s[q[0]]-2,unit='s'),stop=pd.to_datetime(s[q[-1]]+5,unit='s'),drift_min_V=np.nanmin(dr[q]),resistive_min_V=np.nanmin(rs[q]),run=D.run[q[0]],subrun_start=D.subrun[q[0]],subrun_stop=D.subrun[q[-1]],production=bool(D['prod'][q[0]])))
R=pd.DataFrame(R); n=[]
import glob
for r in R.itertuples():
    k=0
    if r.production:
        for sub in {r.subrun_start,r.subrun_stop}: t=pd.read_parquet(f'triggers/triggers_run_{r.run}_{sub}.parquet',columns=['t_wall']).t_wall; k+=int(((t>=r.start.timestamp())&(t<=r.stop.timestamp())).sum())
    n.append(k if r.production else np.nan)
R['triggers_inside']=n; R['reason']=np.where(R.drift_min_V<1,'drift channel tripped and switched off','voltage ramp before data taking'); R.sort_values(['start','arm']).to_csv('cal/hv_exclude.csv',index=False); print(R.to_string())
v,i=D.B_dr_vmon.to_numpy(),D.B_dr_imon.to_numpy(); hit=(i>.1)|(v<692); q=runs(hit,3); B=pd.DataFrame([dict(t=s[x[0]],time=D.t[x[0]],run=D.run[x[0]],subrun=D.subrun[x[0]],duration_s=s[x[-1]]-s[x[0]]+1,v_min=np.nanmin(v[x]),i_max_uA=np.nanmax(i[x])) for x in q]); B.to_csv('cal/b_recharge.csv',index=False); print('B recharges',len(B),'in production',(~B.subrun.str.contains('cos')).sum(),'longer than 5 s',(B.duration_s>5).sum())
S=pd.read_csv('hv_low_all.csv'); S=S[S.kind=='low'].drop(columns=['kind','n','from_start']); S['action']=np.where(S.dur>=5,np.where(S.arm=='B','recorded only (B)','excluded'),np.where((S.arm=='B')&(S.ch=='dr'),'recorded: recharge of the B drift channel',np.where(S.ch=='rs','recorded: 1-4 s excursion of the resistive voltage','recorded'))); S.to_csv('hv_state.csv',index=False); print(S.groupby(['arm','ch','action']).dur.agg(['size','sum']))
