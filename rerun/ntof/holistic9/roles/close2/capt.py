"""capt.py -- second tracks per capture event, 8-12, 12-25, 8-25 ms, both subtractions, with the loss of a track early (early_efficiency), against Geant4 (captrk pairs_final).  Same data events per class."""
import pandas as pd,numpy as np,os
from sept26_prelim_analysis import pass1_tracks as p1
H=os.path.dirname(os.path.abspath(__file__))+'/'; o=pd.read_csv(H+'early2.csv'); N=pd.read_csv(H+'early.csv'); W2='/media/ucla/work/ntof_pass2/'; X=pd.read_csv(W2+'holistic4/captrk/pairs_final.csv'); X=X[X.half=='all'].set_index(['arm','lo','hi']); d=pd.read_parquet(H+'early_tracks.parquet',columns=['arm','own','ms','intensity_e10','tag','event_id']); d=d[d.own&(d.ms>=8)].drop_duplicates(['arm','tag','event_id'])
F=[]
for a in 'AC':
    q=o[(o.arm==a)&(o.hi<=25)].reset_index(drop=True); g=d[d.arm==a]; n=np.histogram(g.ms,np.r_[q.lo,25])[0]; ef=[]
    for lo,hi in zip(q.lo,q.hi):
        z=g[g.ms.between(lo,hi)].sample(3000,random_state=1); v=[]
        for cl,m in (('dedicated',z.intensity_e10>600),('parasitic',z.intensity_e10<=600)):
            try: r=p1.early_efficiency(z.ms[m].to_numpy(),a,cl)
            except Exception as e: r=p1.early_efficiency(z.ms[m].to_numpy(),a,cl[:3])
            v.append(np.asarray(r[0] if isinstance(r,tuple) else r,float))
        ef.append(np.nanmean(np.concatenate(v)))
    ef=np.array(ef); print(a,'efficiency',ef.round(3),'capture share',q.cap_share.round(2).tolist())
    lt=o[(o.arm==a)&(o.lo>=25)]
    for lo,hi in ((8,12),(12,25),(8,25)):
        m=((q.lo>=lo)&(q.hi<=hi)).to_numpy(); r=dict(arm=a,lo=lo,hi=hi)
        for k,e in (('real_silent','e_silent'),('real_time','e_time')):
            L=lt[k].mean(); num=(n*(q[k]/ef-(1-q.cap_share)*L))[m].sum(); den=(n*q.cap_share)[m].sum(); er=np.sqrt(((n*q[e]/ef)[m]**2).sum())/den; sy=.03*(n*(1-q.cap_share)*L)[m].sum()/den if True else 0; f=num/den; er=np.hypot(er,sy); x=X.loc[(a,float(lo),float(hi))]; r.update({k:f,'e_'+k:er,'ratio_'+k:f/x.exp,'er_'+k:f/x.exp*np.hypot(er/f,x.eexp/x.exp)})
        x=X.loc[(a,float(lo),float(hi))]; r.update(exp=x.exp,eexp=x.eexp,captrk=x.data if 'data' in x else np.nan); F.append(r)
F=pd.DataFrame(F); F.to_csv(H+'capt.csv',index=False); print(F.round(2).to_string())
for (lo,hi),z in F.groupby(['lo','hi']):
    for k in ('real_silent','real_time'):
        sd,se=z[k].sum(),z.exp.sum(); print(lo,hi,k,'sum ratio %.2f +- %.2f'%(sd/se,sd/se*np.hypot((z['e_'+k]**2).sum()**.5/sd,(z.eexp**2).sum()**.5/se)),' C-A data %.2f +- %.2f, expected %.2f'%(z[k].iloc[1]-z[k].iloc[0],(z['e_'+k]**2).sum()**.5,z.exp.iloc[1]-z.exp.iloc[0]))
