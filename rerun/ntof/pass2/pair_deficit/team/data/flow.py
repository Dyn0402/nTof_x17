"""flow.py -- cut flow of singles and of second tracks: fraction of tracked events with >=2 tracks (>=25 ms, cumulative cuts), and the rate-fit intercept at each step -> flow.csv"""
from lib import *
E=np.array([25,30,35,40,45,50,55,60,67,75.])
def fit(ms,n):
    n1=np.histogram(ms,E)[0]; n2=np.histogram(ms[n>=2],E)[0]; f=n2/n1; e=np.sqrt(np.maximum(n2,1))/n1; w=1/e**2; rho=n1/np.diff(E)
    X=np.c_[np.ones(9),rho]; C=np.linalg.inv(X.T@(X*w[:,None])); b=C@X.T@(w*f); return b[0],C[0,0]**.5,(((f-X@b)**2)*w).sum(),n1.sum(),n2.sum()
rows=[]
for a in 'AC':
    d=get(['track_id','gated_reco','in_acceptance','gated','gated_uncensored','gated_precut','gated_nomap','tanx','tany','x_t0','y_t0','angle_calibrated','censored_window','low_charge','x_local','y_local','ntof_run','bunch','tag'],a)
    p=d[(~d.cosmic)&d.ms.notna()]; print(a,'rows',len(d),'production',len(p),'no-time non-cosmic',int(((~d.cosmic)&d.ms.isna()).sum()))
    dup=d.duplicated(['run','subrun','event_id','track_id']).sum(); g=p.groupby('ev'); 
    nt=d.groupby('ev').tag.nunique().max() if 0 else None
    print('  duplicate (event,track_id):',dup,' events with >1 distinct time:',int((g.ms.nunique()>1).sum()))
    q=p[(p.ms>=25)&(p.ms<75)]
    acc=(q.tanx.abs()<.5)&(q.tany.abs()<.5)
    steps=[('all rows (track 0 + gated)',np.ones(len(q),bool)),('gated_reco (coincident, plausible)',q.gated_reco),('|tan|<0.6 frozen & <0.5 v(t)+map',acc),
           ('not censored_window',~q.censored_window),('quality flags/low_charge',~q.low_charge),('gated (view)',q.gated),('x_t0<=300',q.x_t0<=300),('y_t0<=300',q.y_t0<=300),('angle_calibrated',q.angle_calibrated)]
    m=np.ones(len(q),bool)
    for s,c in steps:
        m=m&np.asarray(c,bool); r=q[m]; h=r.groupby('ev').agg(n=('ms','size'),ms=('ms','first')); A,s_,chi,n1,n2=fit(h.ms.to_numpy(),h.n.to_numpy())
        rows.append(dict(arm=a,step=s,tracks=len(r),ev1=n1,ev2=n2,frac=100*n2/n1,a=100*A,a_err=100*s_,chi2_7=chi))
T=pd.DataFrame(rows); T.to_csv('flow.csv',index=False); print(T.round(3).to_string())
