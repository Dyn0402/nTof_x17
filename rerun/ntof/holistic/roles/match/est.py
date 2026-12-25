"""est.py -- best linear arrival-time estimator from the charge profiles against the present tc = t0 + u50.
w ~ C^-1 r with C the in-time covariance and r the response measured on off-time wall-tagged tracks (-150..400 ns).  Trained on even events, tested on odd."""
from common import *; import pandas as pd,numpy as np
D=pd.read_parquet('feat_AC.parquet'); qs=['q5','q10','q25','q50','q75','q90','q95']; out={}
for a in'AC':
    d=D[D.arm==a].copy()
    # sampling phase: remove the ftst dependence of every feature (in-time medians)
    F=[p+q for p in'XY' for q in['t0']+qs]
    I=d.intime.values
    raw=d[F].copy()
    for p in'XY':
        for f in[c for c in F if c[0]==p]:
            m=d[I].groupby(p+'ftst')[f].median(); d[f]=d[f]-d[p+'ftst'].map(m).astype(float)
        print(a,p,'median q50 by ftst',d[I].assign(z=raw[p+'q50'][I]).groupby(p+'ftst').z.median().round(0).to_dict())
    # DREAM time stamp 10 ns granularity: the wall residual of the trigger gives the phase
    tw=np.where(np.isfinite(d['tw_'+a]),d['tw_'+a],0)
    sg=lambda x:(np.percentile(x,84)-np.percentile(x,16))/2
    ev=(d.event_id.values%2==0); d['tc']=(d.Xq50+d.Yq50)/2
    X=d[F].values; med=np.median(X[I],0); X=np.clip(X-med,-600,600)
    core=(~I)&(d.off.values>-150)&(d.off.values<400)
    def resp(Z,s): # robust slope: medians in bins of off
        b=[(-150,-60),(-60,-30),(30,80),(80,140),(140,220),(220,300),(300,400)]; xs=[];ys=[];ws=[]
        for l,h in b:
            k=s&(d.off.values>=l)&(d.off.values<h)
            if k.sum()>15: xs.append(np.median(d.off.values[k])); ys.append(np.median(Z[k],0)); ws.append(np.sqrt(k.sum()))
        xs=np.array(xs);ys=np.array(ys);ws=np.array(ws)**2; return (ws[:,None]*xs[:,None]*ys.reshape(len(xs),-1)).sum(0)/(ws*xs**2).sum()
    r=resp(X,core&ev); C=np.cov(X[I&ev].T)+np.eye(len(F))*25; w=np.linalg.solve(C,r); w/=w@r; best=X@w
    for n,z in(('tc=t0+u50',d.tc.values-np.median(d.tc.values[I])),('start q10',(d.Xq10+d.Yq10).values/2),('end q90',(d.Xq90+d.Yq90).values/2),('mid (q10+q90)/2',(d.Xq10+d.Yq10+d.Xq90+d.Yq90).values/4),('best linear',best)):
        z=z-np.median(z[I]); t=~ev; s=resp(z,core&t)[0]; g=sg(z[I&t])
        cut=np.percentile(np.abs(z[I&t]),90); e=[1-(np.abs(z[(~I)&(d.off.values>=l)&(d.off.values<h)&t])<cut).mean() for l,h in((60,150),(150,300),(300,600),(-600,-150))]
        out[(a,n)]=dict(slope=s,width=g,resolution=g/s,cut90=cut,**{f'rej_{l}':v for l,v in zip(('60_150','150_300','300_600','m600_m150'),e)})
    print(a,'weights',dict(zip(F,np.round(w,2)))); np.savez(f'est_{a}.npz',w=w,med=med,F=np.array(F))
O=pd.DataFrame(out).T.round(3); pd.set_option('display.width',220); print(O.to_string()); O.to_csv('est.csv')
