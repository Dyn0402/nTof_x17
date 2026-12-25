"""match1.py -- per segment, per bunch and per time slice: match fraction, residual offset and 68 % half width -> seg.csv, bunch_match.parquet, tslice.csv"""
from common import *; import pandas as pd,numpy as np
TB=np.array([.9,2,3,5,7,10,15,20,25,30,40,50,60,76])
S=[];BB=[];TS=[]
bt=pd.read_parquet('bunch_all.parquet').set_index(['run','subrun','ntof_run','bunch'])
for f in sorted(glob.glob('slimev/*_events.parquet')):
    p=os.path.basename(f).split('_'); run='_'.join(p[:2]); nt=int(p[-2]); sub='_'.join(p[2:-2])
    e=pd.read_parquet(f); e['ms']=e.t_pred_ns/1e6; q=e[e.is_flash==0].copy(); m=q.matched==1; q['m']=m; R=q.residual_ns[m]
    h=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2 if len(x)>20 else np.nan
    g=q.groupby('bunch'); B=pd.DataFrame(dict(n=g.size(),nm=g.m.sum(),t1=g.ms.min(),t2=g.ms.max(),rmed=q[m].groupby('bunch').residual_ns.median(),rw=q[m].groupby('bunch').residual_ns.std(),da=g.da_ns.first(),dk=g.dk.first()))
    fl=e[e.is_flash==1].groupby('bunch').size(); B['nfl']=fl.reindex(B.index).fillna(0)
    B=B.reset_index(); B['run']=run;B['subrun']=sub;B['ntof_run']=nt; BB.append(B)
    s=dict(run=run,subrun=sub,ntof_run=nt,n=len(q),f=m.mean(),off=R.median(),w68=h(R)); 
    for i,a in enumerate('ABCD'): s['off_'+a]=R[q.arm[m]==i].median(); s['share_'+a]=(q.arm[m]==i).mean()
    S.append(s)
    k=np.digitize(q.ms,TB)-1
    for j in range(len(TB)-1):
        z=k==j; 
        if z.sum(): TS.append(dict(run=run,subrun=sub,ntof_run=nt,t=j,n=z.sum(),nm=m[z].sum(),off=q.residual_ns[z&m].median(),w=h(q.residual_ns[z&m])))
S=pd.DataFrame(S);B=pd.concat(BB);T=pd.DataFrame(TS)
B=B.join(bt[['intensity_e10','has_beam','fitted','n_triggers']],on=['run','subrun','ntof_run','bunch'])
S.to_csv('seg.csv',index=False);B.to_parquet('bunch_match.parquet');T.to_csv('tslice.csv',index=False)
