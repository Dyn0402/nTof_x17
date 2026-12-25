"""Gain per acquisition against pressure, temperature and water (MeteoSwiss GVE, UTC -> CEST), and against v(t)."""
import pandas as pd,numpy as np
R=pd.read_csv('gain_per_tag.csv'); R=R[R.tag.str.match(r'^\d{6}_\d\dH\d\d_\d{3}$')].copy(); R['t0']=pd.to_datetime(R.tag.str[:12],format='%y%m%d_%HH%M'); R['idx']=R.tag.str[-3:].astype(int)
# time of an acquisition: start of the sub-run + index x (median spacing from the registry)
reg=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv',usecols=['tag','t_local','subrun','run']); reg=reg[reg.tag.astype(str).str.match(r'^\d{6}_\d\dH\d\d_\d{3}$')].sort_values('tag')
n=reg.assign(t0=reg.tag.str[:12],i=reg.tag.str[-3:].astype(int)).groupby('t0').i.max(); st=pd.to_datetime(n.index,format='%y%m%d_%HH%M'); gap=pd.Series(np.diff(st.values).astype('timedelta64[s]').astype(float),index=n.index[:-1]); per=(gap/(n.iloc[:-1]+1)); per=per.clip(60,1800); R['dt']=R.tag.str[:12].map(per).fillna(per.median()); R['t']=R.t0+pd.to_timedelta((R.idx+.5)*R.dt,unit='s'); print('median acquisition length [min]',per.median()/60)
w=pd.read_csv('/media/ucla/work/ntof_pass2/gaps/team/foil/env/gve_t_recent.csv',sep=';',usecols=['reference_timestamp','tre200s0','pva200s0','prestas0']); w['t']=pd.to_datetime(w.reference_timestamp,format='%d.%m.%Y %H:%M')+pd.Timedelta(hours=2); w=w.set_index('t').drop(columns='reference_timestamp').astype(float); w['P']=w.prestas0; w['T3']=w.tre200s0.ewm(span=36).mean(); w['H24']=w.pva200s0.ewm(span=288).mean()
for c in ('P','T3','H24'): R[c]=np.interp(R.t.astype('datetime64[s]').astype('int64'),w.index.astype('datetime64[s]').astype('int64'),w[c].interpolate())
R.to_csv('gain_env.csv',index=False)
for a in ('A','C','D'):
    d=R[(R.arm==a)&(R.run>='run_84')|(R.arm==a)&(R.run.str.len()>6)].copy(); s=d.g.std(); k=(d.g-d.g.median()).abs()<4*1.4826*(d.g-d.g.median()).abs().median(); d=d[k]
    X=np.c_[np.ones(len(d)),d.P-965,d.T3-22,d.H24-15,d.v/d.v.median()-1]; w8=np.sqrt(d.n)
    for cols,nm in (([0,1,2],'P,T'),([0,1,2,3],'P,T,H'),([0,4],'v'),([0,1,2,3,4],'all')):
        k_,*_=np.linalg.lstsq(X[:,cols]*w8.to_numpy()[:,None],d.g*w8,rcond=None); r=d.g-X[:,cols]@k_
        print(a,nm,len(d),'coef',np.round(k_[1:],4),'rms before',round(1.4826*(d.g-d.g.median()).abs().median(),4),'after',round(1.4826*(r-r.median()).abs().median(),4),'stat',round((1.25*.42/np.sqrt(d.n)).median(),4))
    dd=d.sort_values('t'); dd['day']=dd.t.dt.floor('D'); print(dd.groupby('day').g.median().round(3).tolist())
p=R.pivot_table(index='tag',columns='arm',values='g'); print(p[['A','C','D','Acos','Ccos']].corr().round(2))
