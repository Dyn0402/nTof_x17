import pandas as pd,numpy as np
P=pd.read_parquet('../gainmem/pulses.parquet'); T=P.unix_ts.values; I=P.intensity_e10.values
EN=pd.read_parquet('../gainmem/env.parquet')
def load(cos,extra=()):
    c=['event_id','tag','arm','run','emax','stamp','fidx','spark']+[f'{v}_{k}' for v in 'xy' for k in ('p0','tan_theta','q_sum','q_u50','q_uend','n_strips','n_sat_strips','n_flagged_strips','quality_ok','chi2','dof','n','m','f')]+list(extra)
    if not cos: c+=['t_wall','t_since_flash_ns','intensity_e10','dca_source_mm','q_rel']
    d=pd.read_parquet('ev.parquet',columns=c,filters=[('cos','==',cos)])
    if cos:
        k=d.stamp.astype(int); mx=d.emax.groupby([d.run,k]).transform('max'); d['u']=d.stamp+900*np.minimum(d.event_id/mx,1)*(d.fidx.groupby([d.run,k]).transform('max')+1)/3
    else: d['u']=d.t_wall-7200
    s=np.sqrt(1+d.x_tan_theta**2+d.y_tan_theta**2)
    for v in 'xy': d['l'+v]=np.log(d[f'{v}_q_sum'].clip(lower=1)/s)
    d=d[(d.spark==0)&(abs(d.x_tan_theta)<.6)&(abs(d.y_tan_theta)<.6)&(d.x_q_sum>0)&(d.y_q_sum>0)&((d.arm=='D')|((d.x_n_flagged_strips==0)&(d.y_n_flagged_strips==0)))]
    d=d[(d.arm!='D')|((d.x_n_flagged_strips<.35*d.x_n_strips)&(d.y_n_flagged_strips<.35*d.y_n_strips))]
    i=np.searchsorted(T,d.u.values,side='right'); d['since']=d.u-T[np.clip(i-1,0,None)]; d['next']=np.where(i<len(T),T[np.clip(i,0,len(T)-1)]-d.u,9e9)
    d['P']=np.interp(d.u,EN.u,EN.P); return d
def norm(d,cell=20):
    for v in 'xy':
        k=(d.x_p0//cell)*1000+(d.y_p0//cell); m=d['l'+v].groupby([d.arm,k]).transform('median'); a=(np.hypot(d.x_tan_theta,d.y_tan_theta)//.05); r=d['l'+v]-m; d['r'+v]=r-r.groupby([d.arm,a]).transform('median')
    return d
def med(x): return x.median(),1.25*(x.quantile(.84)-x.quantile(.16))/2/np.sqrt(max(len(x),1))
