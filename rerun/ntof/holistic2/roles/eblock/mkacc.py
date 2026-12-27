"""mkacc.py -- all-run share of tracks on working channels: acc_blocked_all.csv (arm,cls,lo,hi,ms,n,acc,err, the format of r5/cal/acc_blocked.csv) and table1_norm-like file for eeff.
acc = direct count in the 20 acquisitions (limit = half pick-up), relative to the late plateau, x acceptance() averaged over all campaign runs (weight = acquisitions) / acceptance() averaged over the same 20 acquisitions.
The model ratio is used only where acceptance() > 0.05, and is clipped to 0.5-2.  err = quadrature of run-to-run scatter / sqrt(20), half of |model - direct|, half of the change from the 0.25 to the 0.7 limit."""
import numpy as np,pandas as pd
from accept import Acceptance
A=Acceptance(); G=pd.read_csv('closure_mean.csv'); T=pd.read_csv('closure.csv'); D=pd.read_parquet('donors.parquet'); D=D[(D.tanx.abs()<.5)&(D.tany.abs()<.5)]; R=pd.read_csv('run_scale.csv'); O=[]
for a in 'ACD':
    g=D[D.arm==a].sample(300,random_state=5); f=lambda t,I,r:A(a,np.full(len(g),t),I,r,g.x_local.to_numpy(),g.y_local.to_numpy(),g.tanx.to_numpy(),g.tany.to_numpy(),error=False)[0].mean()
    for c,I in (('ded',840.),('par',405.)):
        q=G[(G.arm==a)&(G.cls==c)].sort_values('lo'); late=q[q.lo>=26].direct.mean(); rs=R[(R.arm==a)&(R.cls==c)]; s20=T[(T.arm==a)&(T.cls==c)].drop_duplicates('key').run.to_numpy()
        for r in q.itertuples():
            t=(r.lo+r.hi)/2; k=1.
            if .05<r.model<.995:
                v={u:f(t,I,u) for u in rs.run}; k=np.clip(np.average([v[u] for u in rs.run],weights=rs.n_acq)/max(np.mean([v.get(u,r.model) for u in s20]),1e-6),.5,2)
            acc=min(r.direct/late*k,1.); O.append(dict(arm=a,cls=c,lo=r.lo,hi=r.hi,ms=t,n=int(rs.n_acq.sum()),acc=acc,err=float(np.sqrt((r.run_sd**2/20)+(.5*(r.model-r.direct/late))**2+(.5*r.model_err)**2)),run_sd=r.run_sd/late,k=k))
O=pd.DataFrame(O); O.drop(columns=['run_sd','k']).round(5).to_csv('acc_blocked_all.csv',index=False)
O.rename(columns=dict(acc='mean',run_sd='std')).drop(columns=['k','err']).round(5).to_csv('table1_final.csv',index=False); print(O[(O.lo<12)|(O.arm=='D')].pivot(index=['lo','hi'],columns=['arm','cls'],values=['acc','err','k']).round(3).to_string())
