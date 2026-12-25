"""Truncated mean along the track from the fitted charge per 60 ns depth slice (stage 2 q_profile), 12B electrons >= 25 ms, against the total charge."""
import pandas as pd,numpy as np,glob,sys
from dedx import shape,two
RUNS=sys.argv[1].split(',') if len(sys.argv)>1 else ['145','104','108','112','116','120','124','128']
v={'A':38.6,'C':28.1}; gap={'A':27.7,'C':29.1}; T=pd.read_parquet('trkscint.parquet',columns=['run','subrun','tag','event_id','arm','track_id','t_since_flash_ns','x_local','y_local','tanx','tany','x_q_sum'],filters=[('t_since_flash_ns','>',25e6)])
T=T[T.run.isin(['run_'+r for r in RUNS])]; out=[]
for a in 'AC':
    L=[]
    for r in RUNS:
        for f in glob.glob(f'/media/ucla/work/ntof_pass2/stage2/run_{r}/*/{a}/*candidates.parquet'):
            c=pd.read_parquet(f,columns=['event_id','plane','track_id','q_profile','q_sum','acq_tag','n_sat_strips']); c=c[c.track_id==0]; L.append(c)
    c=pd.concat(L); X=c[c.plane=='x'].merge(c[c.plane=='y'],on=['acq_tag','event_id'],suffixes=('_x','_y')); t=T[T.arm==a]
    m=X.merge(t,left_on=['acq_tag','event_id'],right_on=['tag','event_id']); m=m[(m.x_q_sum/m.q_sum_x-1).abs()<.01]; print(a,'joined',len(m),'of',len(t))
    P=np.stack(m.q_profile_x)+np.stack(m.q_profile_y); sec=np.sqrt(1+m.tanx**2+m.tany**2).to_numpy(); gm=pd.read_csv(f'gainmap_{a}.csv').set_index('c').iloc[:,0]; cell=((m.x_local+200)//8).astype(int)*100+((m.y_local+200)//8).astype(int); g=np.exp(cell.map(gm).fillna(0).to_numpy()); P=P/(sec*g)[:,None]
    prof=np.median(P,0); mean=P.clip(0,np.quantile(P,.99)).mean(0); nb=int(np.floor(gap[a]/(v[a]*.06))); print(a,'mean slice charge',mean.round(0)); print('bins',nb)
    np.save(f'prof_{a}.npy',mean)
    n=[f'{a} total',]; l=np.log(P.sum(1)); out.append(dict(s=f'{a} total',**shape(l),**two(l)))
    B=P[:,:nb]/mean[:nb]                       # flat response per slice
    l=np.log(B.sum(1)); out.append(dict(s=f'{a} sum in gap',**shape(l),**two(l)))
    for w in (2,3,4):
        k=nb//w; S=B[:,:k*w].reshape(len(B),k,w).sum(2); S.sort(1)
        for fr in (.5,.7,.85):
            j=max(1,int(round(fr*k))); tm=S[:,:j].mean(1); l=np.log(np.maximum(tm,1e-3)); q=two_tr=None
            R=np.random.default_rng(3); i,jx=R.integers(0,len(B),(2,len(B))); S2=(B[i]+B[jx])[:,:k*w].reshape(len(B),k,w).sum(2); S2.sort(1); t2=S2[:,:j].mean(1)
            out.append(dict(s=f'{a} trunc {fr} w{w} ({k} samples)',**shape(l),eff10=np.mean(t2>np.quantile(tm,.9)),eff5=np.mean(t2>np.quantile(tm,.95))))
O=pd.DataFrame(out); print(O.round(3).to_string()); O.to_csv('trunc.csv',index=False)
