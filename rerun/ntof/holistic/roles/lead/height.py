"""Height of the triggers on the SiPM walls from the two ends of the fired bar group (ln(top/bottom)), calibrated on late pointing tracks; early trackless / tracked and late trackless / tracked. Prediction written before running: a source at the valve (above the capsule) shifts early trackless triggers UP by tens of mm."""
import os,glob,sys; os.environ.setdefault('WORK_DATA','/media/ucla/work'); os.environ.setdefault('X17_W_STRIP','35.1'); sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import numpy as np,pandas as pd
from sept26_prelim_analysis import pass1_tracks as p,paths
runs=sys.argv[1:] or ['run_100','run_116','run_156']; R=[]
for run in runs:
    T=p.read(['event_id','arm','subrun','y_local','x_p0','tany','gated','dca_source_mm'],runs=[run])
    for f in sorted(glob.glob(str(paths.slim_dir()/f'ntof_hits_{run}_*.parquet')))[:8]:
        sub=os.path.basename(f)[len(f'ntof_hits_{run}_'):-8]; h=pd.read_parquet(f,columns=['eventId','family','arm','detn','dt_ns','amp','tof','is_control'])
        h=h[~h.is_control.astype(bool)]; L={'A':-15,'B':10,'C':2,'D':0}; h=h[(h.dt_ns-h.arm.astype(str).map(L)).abs()<25]
        w=h[h.family=='WAL'].copy(); w['g']=(w.detn-1)//2; w['odd']=(w.detn%2).astype(int); x=w.groupby(['eventId','arm','g','odd'],observed=True).agg(amp=('amp','max'),tof=('tof','min')).unstack('odd').dropna()
        x=pd.DataFrame(dict(r=np.log(x[('amp',1)]/x[('amp',0)]),s=x[('amp',1)]+x[('amp',0)],ms=x[('tof',1)]/1e6)).reset_index(); x=x.sort_values('s').drop_duplicates(['eventId','arm'],keep='last')
        ps=h[(h.family=='PSS')&(h.amp>110)][['eventId','arm']].drop_duplicates(); x=x.merge(ps,on=['eventId','arm'])
        t=T[(T.subrun==sub)&T.gated.fillna(False)]; n=t.groupby(['event_id','arm'],observed=True).size().rename('n').reset_index(); t1=t.drop_duplicates(['event_id','arm'],keep=False)
        for d in (x,n,t1): d['arm']=d.arm.astype(str)
        x=x.merge(n,left_on=['eventId','arm'],right_on=['event_id','arm'],how='left').drop(columns='event_id').merge(t1[['event_id','arm','y_local','tany','dca_source_mm']],left_on=['eventId','arm'],right_on=['event_id','arm'],how='left'); x['run']=run; R.append(x)
X=pd.concat(R); X['n']=X.n.fillna(0); X.to_parquet('/media/ucla/work/ntof_pass2/holistic/lead/height.parquet'); W=100.  # wall ~100 mm behind the strips: refined below by the fit
print(len(X))
for a in 'ACD':
    x=X[X.arm==a]; c=x[(x.ms>30)&(x.n==1)&(x.dca_source_mm<30)]
    out=[]
    for g,q in c.groupby('g'):
        A=np.c_[np.ones(len(q)),q.y_local,q.tany]; b=np.linalg.lstsq(A,q.r,rcond=None)[0]; res=q.r-A@b; lev=b[2]/b[1]; out.append((g,b[0],b[1],lev,res.std()/abs(b[1])))
    B=pd.DataFrame(out,columns=['g','c0','k','lever_mm','res_mm']).set_index('g'); print(a,B.round(4).to_string())
    x=x.assign(y=(x.r-x.g.map(B.c0))/x.g.map(B.k)); row=[]
    for lo,hi in((2,4),(4,6),(6,8),(8,11),(11,15),(15,20),(20,30),(30,50),(50,76)):
        m=x.ms.between(lo,hi); f=lambda s:f'{s.median():7.1f}+-{1.25*s.std()/max(len(s),1)**.5:4.1f} (iqr {s.quantile(.75)-s.quantile(.25):4.0f}, n {len(s)})'; row.append((f'{lo}-{hi}',f(x.y[m&(x.n==0)]),f(x.y[m&(x.n>=1)])))
    print(pd.DataFrame(row,columns=['ms','trackless height at the wall','tracked']).to_string())
