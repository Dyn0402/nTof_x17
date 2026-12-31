"""regressors on a common 1-min grid (true UTC): pressure, outdoor T and vapour (3 h, 24 h), mixer T, v(t) of the drift, currents, dose filters"""
import pandas as pd,numpy as np,glob
G=np.arange(1785000000,1786400000,60.)
w=pd.read_csv('/media/ucla/work/ntof_pass2/gaps/team/foil/env/gve_t_recent.csv',sep=';',usecols=['reference_timestamp','tre200s0','pva200s0','prestas0']); wu=pd.to_datetime(w.reference_timestamp,format='%d.%m.%Y %H:%M').values.astype('datetime64[s]').astype(float); w=w.drop(columns='reference_timestamp').astype(float).interpolate()
E=pd.DataFrame({'u':G}); E['P']=np.interp(G,wu,w.prestas0)-968; E['To']=np.interp(G,wu,w.tre200s0.ewm(span=36).mean())-22; E['H']=np.interp(G,wu,w.pva200s0.ewm(span=288).mean())-15; E['Hf']=np.interp(G,wu,w.pva200s0)-15
f=[pd.read_csv(x,usecols=['timestamp','argon_temp_c','total_flow_lnh','iso_pct_meas']) for x in sorted(glob.glob('/media/ucla/work/ntof_pass2/gaps/team/foil/env/gas_flow_2026-0[78]*.csv')) if '2026-07-2' in x or '2026-07-3' in x or '2026-08' in x]
f=pd.concat(f); f['u']=pd.to_datetime(f.timestamp).values.astype('datetime64[s]').astype(float)-7200; f=f.sort_values('u'); g=f.groupby((f.u//60)*60)[['argon_temp_c','total_flow_lnh','iso_pct_meas']].median()
E['Tm']=np.interp(G,g.index,g.argon_temp_c)-21; E['flow']=np.interp(G,g.index,g.total_flow_lnh); E['iso']=np.interp(G,g.index,g.iso_pct_meas)
E['Tm2']=E.Tm.ewm(alpha=1/120).mean()
v=pd.read_parquet('/media/ucla/work/ntof_pass1/vt/vt_smooth.parquet'); v['u']=v.tm.values.astype('datetime64[s]').astype(float)-7200
for a in 'ACD': 
    x=v[(v.arm==a)].sort_values('u'); print(a,x.trigger.value_counts().to_dict(),x.v_fit.describe()[['min','50%','max']].tolist()); 
    for tr in x.trigger.unique(): print('  ',tr,x[x.trigger==tr].v_fit.median())
    med=x.groupby('trigger').v_fit.transform('median'); E['v'+a]=np.interp(G,x.u,np.log(x.v_fit/med))
H=pd.read_parquet('../../holistic2/tables/cache/hv.parquet',columns=['t']+[f'{a}_rs_{k}' for a in 'ACD' for k in('imon','vmon')]); hu=H.t.values.astype('datetime64[ms]').astype(float)/1e3-7200; m=H.drop(columns='t').groupby((hu//60)*60).mean()
for c in m: E[c]=np.interp(G,m.index,m[c])
P=pd.read_parquet('pulses.parquet'); I=np.histogram(P.unix_ts,np.r_[G,G[-1]+60],weights=P.intensity_e10)[0]; n=np.histogram(P.unix_ts,np.r_[G,G[-1]+60])[0]; E['I']=I/60.; E['pulses']=n
on=E.I[(E.u>P.unix_ts.max()-14*86400)&(E.I>0)]; print('mean rate with beam 1e10/s',on.mean(),'median',on.median()); 
np.random.seed(0)
E.to_parquet('env.parquet'); print(E.describe().T.to_string())
