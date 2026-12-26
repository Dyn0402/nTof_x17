"""deliver.py -- the tables: out/b_tracks.parquet (one row per B track with usable quality flags, beam runs >= 79), out/b_bunches.parquet (cathode state per bunch), out/b_acquisitions.csv (per sub-run), class_counts.csv.  sig_tan = spread minus (in quadrature) the spread of chamber A about the same direction (0.0665, 0.136), i.e. the part that B adds"""
import numpy as np,pandas as pd,os; from gas import *
wB=water(33.2/R,700/GAP); os.makedirs('out',exist_ok=True); CX,CY=1.056,1.045
SX=np.array([[4.5,.254,.351],[5.5,.188,.291],[6.5,.158,.246],[7.5,.139,.226],[8.5,.126,.208],[9.5,.119,.201],[11,.112,.187],[13,.104,.180],[15,.099,.173],[17,.094,.168],[19,.093,.162],[21.5,.092,.166],[24.5,.089,.165],[27.5,.091,.164],[31.5,.087,.169]])  # test1.py, test half: spread of tan about the capsule direction, x and y
def cls(v): return pd.cut(v,[-1,5,8,14,24,99],labels=['V','IV','III','II','I'],right=False)
O=pd.read_parquet('cache/state.parquet'); O['sub']=O['sub'].astype(str); O['v_true_x']=O.v/R; O['V_cathode']=Vofv(O.v.to_numpy()/R,wB); O['quality']=cls(O.v); O['jump']=O.since==0
O.rename(columns=dict(sub='subrun',t='t_local_unix',pi='protons',v='v_state',since='s_since_recharge',Ileak='mesh_leak_uA',jump='recharge',dip='hv_dips'))[['run','subrun','ntof_run','bunch','t_local_unix','protons','v_state','v_sd','V_cathode','s_since_recharge','recharge','hv_dips','mesh_leak_uA','quality']].to_parquet('out/b_bunches.parquet',index=False)
b=pd.read_parquet('cache/b.parquet',columns=['run','sub','tag','ev','ti','cos','ms','bunch','t','x_local','y_local','x_w','y_w','x_tan_err','y_tan_err','x_q_sum','y_q_sum','x_dchi2','y_dchi2','gated','wall_B','plastic_B','coinc_B','x_p0_err']); b=b[~b.cos]; b['sub']=b['sub'].astype(str); n0=len(b)
b=b.merge(O[['run','sub','bunch','v','v_sd','V_cathode','since','quality']],on=['run','sub','bunch']); print('tracks',n0,'with a state',len(b))
b['tanx']=b.x_w*1000/b.v/CX; b['tany']=-b.y_w*1000/b.v/CY/np.maximum(.977+.56/b.v,1)   # yscale.py: y slopes come out 2-7 % steep below 300 V
b['spread_x']=np.interp(b.v,SX[:,0],SX[:,1]); b['spread_y']=np.interp(b.v,SX[:,0],SX[:,2]); b['sig_tanx']=np.sqrt(np.maximum(b.spread_x**2-.0665**2,.02**2)); b['sig_tany']=np.sqrt(np.maximum(b.spread_y**2-.136**2,.02**2))
b['miss_mm']=(b.x_local-14-239.1*b.tanx)/np.hypot(1,b.tanx); bal=abs(np.log(b.x_q_sum.clip(1)/b.y_q_sum.clip(1))); b['clean']=(b.tanx.abs()<.5)&(b.tany.abs()<.5)&(bal<.7)&(np.minimum(b.x_dchi2,b.y_dchi2)>400)&(b.ti==0)
T=b.rename(columns=dict(sub='subrun',ev='event_id',ti='track_id',v='v_state',since='s_since_recharge',t='t_local_unix',gated='gated_pass2'))[['run','subrun','tag','event_id','track_id','ms','bunch','t_local_unix','s_since_recharge','v_state','v_sd','V_cathode','quality','clean','x_local','y_local','tanx','tany','spread_x','spread_y','sig_tanx','sig_tany','miss_mm','gated_pass2','coinc_B','wall_B','plastic_B']]
for c in T.select_dtypes('float64').columns:
    if c!='t_local_unix': T[c]=T[c].astype('float32')
assert not T.duplicated(['run','subrun','tag','event_id','track_id']).any(); T.to_parquet('out/b_tracks.parquet',index=False)
o=[]
for (r,s),g in O.groupby(['run','sub']):
    dt=g.t.diff().clip(0,20).fillna(0); q=T[(T.run==r)&(T.subrun==s)] if False else None; o.append(dict(run=r,subrun=s,hours=dt.sum()/3600,recharges=int(g.jump.sum()),hv_dips=int(g.dip.sum()),leak_uA=g.Ileak.median(),v_median=g.v.median(),**{f'time_{c}':dt[g.quality==c].sum()/3600 for c in ('I','II','III','IV','V')}))
A=pd.DataFrame(o); k=T[T.ms>=12]; n=k[k.clean].groupby(['run','subrun','quality'],observed=False).size().unstack().add_prefix('clean_tracks_').reset_index(); n.columns=[str(c) for c in n.columns]; A=A.merge(n,on=['run','subrun'],how='left'); A.round(3).to_csv('out/b_acquisitions.csv',index=False)
rows=[]
for c in ('I','II','III','IV','V'):
    q=T[(T.quality==c)&T.coinc_B]; f=lambda m:int(m.sum()); rows.append(dict(quality=c,hours=A['time_'+c].sum(),tracks_12ms=f(q.ms>=12),clean_12ms=f((q.ms>=12)&q.clean),clean_25ms=f((q.ms>=25)&q.clean),clean_pointing_25ms=f((q.ms>=25)&q.clean&(q.miss_mm.abs()<40)),gated_before_25ms=f((q.ms>=25)&q.gated_pass2)))
K=pd.DataFrame(rows); print(K.round(1).to_string()); K.to_csv('class_counts.csv',index=False); print('hours',A.hours.sum(),'recharges',A.recharges.sum())
