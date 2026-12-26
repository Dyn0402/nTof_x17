"""inj_ev.py -- injected real late tracks: share found again (gated candidate pair within 3 mm in both views) by pass-2 waveform treatment and by live_cm"""
import numpy as np,pandas as pd,sys
T=pd.read_parquet('inj/truth.parquet'); o=[]
for m in ('pass2','live'):
    C=pd.read_parquet(f'inj/out/{m}.candidates.parquet'); C=C[C.event_id.isin(T.host)]
    for q in T.itertuples():
        r=dict(mode=m,ms=q.ms,fx=q.fx,fy=q.fy); 
        for p in 'xy':
            c=C[(C.event_id==q.host)&(C.plane==p)]; mid0=getattr(q,p+'_p0')+14*getattr(q,p+'_tan'); mid=c.p0+14*c.tan_theta; d=(mid-mid0).abs(); ok=len(c)>0 and d.min()<3; r['n'+p]=len(c); r[p]=ok; r['dt'+p]=abs(c.tan_theta.loc[d.idxmin()]-getattr(q,p+'_tan')) if ok else np.nan; r['q'+p]=c.q_sum.loc[d.idxmin()]/getattr(q,p+'_q') if ok else np.nan
        o.append(r)
R=pd.DataFrame(o); R['both']=R.x&R.y; R['good']=R.both&(R.dtx<.05)&(R.dty<.05); R.to_parquet('inj/result.parquet'); R['bin']=pd.cut(R.ms,[12,16,20,22,24,30,80])
print(R.groupby(['mode','bin'],observed=True).agg(n=('ms','size'),charge_x=('fx','mean'),charge_y=('fy','mean'),x=('x','mean'),y=('y','mean'),both=('both','mean'),both_and_angle=('good','mean'),cand_x=('nx','mean'),cand_y=('ny','mean'),dtanx=('dtx','median'),dtany=('dty','median'),qx=('qx','median'),qy=('qy','median')).round(3).to_string())
k=(R.fy>.9)&(R.fx>.9); print('charge fully on working channels (> 90 % in both views):'); print(R[k].groupby(['mode','bin'],observed=True).agg(n=('ms','size'),both=('both','mean'),angle=('good','mean')).round(3).to_string())
