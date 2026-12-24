"""lost2.py -- in >=25 ms events with >=2 rows, what the extra rows are: gate flags failed, separation, time, charge, against correlated gated pairs"""
from lib import *
for a in 'AC':
    q=get(['track_id','gated_reco','gated','tanx','tany','x_t0','y_t0','x_local','y_local','x_plausible','y_plausible','x_quality_ok','y_quality_ok','xy_time_ok','dtc_ns','x_q_sum','y_q_sum','x_n_strips','y_n_strips','coinc_A','coinc_C','wall_A','wall_C','x_split_child','y_split_child','x_rescued','y_rescued','chi2dof_x','chi2dof_y'],a)
    q=q[(~q.cosmic)&(q.ms>=25)&(q.ms<75)]; n=q.groupby('ev').ms.transform('size'); s=q[n==1]; m=q[n>=2]
    f=lambda x:pd.Series(dict(n=len(x),gated_reco=x.gated_reco.mean(),gated=x.gated.mean(),xpl=x.x_plausible.mean(),ypl=x.y_plausible.mean(),xq=x.x_quality_ok.mean(),yq=x.y_quality_ok.mean(),xytime=x.xy_time_ok.mean(),adtc=x.dtc_ns.abs().median(),steep=((x.tanx.abs()>.5)|(x.tany.abs()>.5)).mean(),qx=x.x_q_sum.median(),qy=x.y_q_sum.median(),ns=x.x_n_strips.median(),t0=x.x_t0.median(),wall=x['wall_'+a].mean(),split=(x.x_split_child|x.y_split_child).mean(),resc=(x.x_rescued|x.y_rescued).mean(),chi=x.chi2dof_x.median()))
    print(a); print(pd.DataFrame({'single':f(s),'multi id0':f(m[m.track_id==0]),'multi id0 gated':f(m[(m.track_id==0)&m.gated_reco]),'multi id1':f(m[m.track_id==1]),'multi id2+':f(m[m.track_id>1])}).round(3).to_string())
    x=m.sort_values(['ev','track_id']).groupby('ev'); z=x.head(2); z0=z[z.track_id==0].set_index('ev'); z1=z[z.track_id==1].set_index('ev'); j=z0.join(z1,rsuffix='2',how='inner')
    j['sep']=np.maximum((j.x_local-j.x_local2).abs(),(j.y_local-j.y_local2).abs())
    j['cls']=np.select([j.gated&j.gated2,j.gated_reco&j.gated_reco2,j.gated_reco|j.gated_reco2],['both gated','both reco','one'],'none')
    j['mins']=np.minimum((j.x_local-j.x_local2).abs(),(j.y_local-j.y_local2).abs())
    print(j.groupby('cls').agg(n=('sep','size'),sepmed=('sep','median'),minsep=('mins','median'),wall=('wall_'+a,'mean')).round(2)); print(pd.crosstab(j.cls,pd.cut(j.sep,[0,6,12,24,40,80,120,400])))
