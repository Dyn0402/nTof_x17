"""Two overlapping electrons against one, after the real reconstruction (pair_sim.py): total charge and truncated mean along the depth, single-track events."""
import pandas as pd,numpy as np,sys
from lever_sim import auc
nb={'A':11,'C':17}; out=[]
for a in sys.argv[1:]:
    d=pd.read_parquet(f'pairs_{a}.parquet'); d=d[(d.x_ok==True)&(d.y_ok==True)&d.x_prof.notna()&d.y_prof.notna()].copy(); mean=np.load(f'prof_{a}.npy')[:nb[a]]
    d['sec']=np.sqrt(1+d.x_tan_theta.astype(float)**2+d.y_tan_theta.astype(float)**2); d['Q']=(d.x_q_sum+d.y_q_sum)/d.sec; P=(np.stack(d.x_prof)+np.stack(d.y_prof))[:,:nb[a]]/d.sec.to_numpy()[:,None]
    d['qx']=[sum(v) for v in d.x_prof]; print(a,'profile sum / q_sum',(d.qx/d.x_q_sum).median())
    s=d.np==1; m1=P[s].clip(0,np.quantile(P[s],.99)).mean(0); B=P/m1
    for w,fr in ((2,.7),(3,.7),(2,.85),(4,.7)):
        k=nb[a]//w; S=np.sort(B[:,:k*w].reshape(len(B),k,w).sum(2),1); d[f'T{w}_{fr}']=S[:,:max(1,int(round(fr*k)))].mean(1)
    d['chi']=np.maximum(d.x_chi2/d.x_dof,d.y_chi2/d.y_dof).astype(float); d['nsat']=d.x_n_sat_strips+d.y_n_sat_strips
    # data-like extra gain spread (13 % in quadrature)
    R=np.random.default_rng(1); j=np.exp(R.normal(0,.13,len(d)))
    print(a,'n1',s.sum(),'n2',(~s).sum(),'two tracks found: single',(d.n_tracks[s]>1).mean().round(3),'pair <1.5 mm',(d.n_tracks[(~s)&(d.sep<1.5)]>1).mean().round(3),'1.5-3',(d.n_tracks[(~s)&(d.sep>1.5)]>1).mean().round(3),'s68 lnQ single',np.round(np.diff(np.quantile(np.log(d.Q[s].astype(float)*j[s]),[.16,.84]))[0]/2,3),'chi med',d.chi[s].median().round(2),d.chi[~s].median().round(2))
    e=d[d.n_tracks==1]; jj=j[(d.n_tracks==1).to_numpy()]
    for v in ['Q','chi']+[c for c in d if c.startswith('T')]:
        x=e[v].astype(float)*(jj if v!='chi' else 1); s1=x[e.np==1]; s2=x[e.np==2]; r=dict(arm=a,var=v,n1=len(s1),n2=len(s2),auc=auc(s1.to_numpy(),s2.to_numpy()))
        for q,nm in ((.9,'eff10'),(.95,'eff5'),(.99,'eff1')): r[nm]=(s2>s1.quantile(q)).mean()
        r['e10']=np.sqrt(r['eff10']*(1-r['eff10'])/len(s2)+ (.35**2)*.09/len(s1)*4); r['med2/1']=s2.median()/s1.median(); out.append(r)
O=pd.DataFrame(out); print(O.round(3).to_string()); O.to_csv('pair_res.csv',index=False)
