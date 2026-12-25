"""late_loss5.py -- what are the late strong candidates that DREAM did not record (runs 88-139, t > 30 ms)?
Tests: (a) gaps in the DREAM event number at the miss (event written but lost) (b) a DREAM trigger displaced in time (c) wall-plastic time difference (d) both ends / asymmetry (e) neighbours in time in the pulse tree"""
import pandas as pd,numpy as np,glob,os,warnings; warnings.filterwarnings('ignore')
from busy import times,H0
C=pd.read_parquet('late_cand.parquet'); C['m']=~C.hit; C=C[(C.t>30e6)&(C.run>84)]
print('dt quantiles missed',np.percentile(C[C.m].dt,[5,16,50,84,95]).round(1),'hit',np.percentile(C[C.hit].dt,[5,16,50,84,95]).round(1))
print('asym abs med missed',C[C.m].asym.abs().median(),'hit',C[C.hit].asym.abs().median(),' both bars',((C.p1>30)&(C.p2>30)).groupby(C.m).mean().round(3).to_dict())
G=[];H=[]
for f in sorted(glob.glob('cand/run_1[0-3]*.parquet'))+glob.glob('cand/run_86*.parquet'):
    n=os.path.basename(f)[:-8]; run=int(n.split('_')[1]); E=pd.read_parquet(H0+f'match/slimev/{n}_events.parquet').sort_values(['bunch','t_pred_ns']); off=times(n)
    x=E.eventId.to_numpy(); b=E.bunch.to_numpy(); s=b[1:]==b[:-1]; de=np.diff(x)[s]; G.append((n,s.sum(),(de>1).sum(),(de-1)[de>1].sum()))
    c=C[(C.run==run)&C.bunch.isin(b)&C.m]; D=E.bunch.to_numpy()*1e9+np.maximum(E.t_pred_ns.to_numpy(),0); P=pd.read_parquet(f'pulses/{n}.parquet',columns=['bunch','t_ns','det','mV']); pk=np.sort((P.bunch.to_numpy()*1e9+P.t_ns.to_numpy())[(P.t_ns>28e6)&(P.mV>15)])
    for z,q in (('miss',c),('hit',C[(C.run==run)&C.bunch.isin(b)&C.hit].iloc[::20])):
        k=q.bunch.to_numpy()*1e9+q.t.to_numpy(); 
        for w in (100,1000,10000,100000): H.append((run,z,w,len(k),(np.searchsorted(pk,k+w)-np.searchsorted(pk,k+60)).sum() ,(np.searchsorted(pk,k-60)-np.searchsorted(pk,k-w)).sum()))
        kk=k-off[q.arm.to_numpy()]; j=np.clip(np.searchsorted(D,kk),1,len(D)-1); d=np.where(abs(D[j]-kk)<abs(D[j-1]-kk),D[j]-kk,D[j-1]-kk); H.append((run,z,-1,len(k),(abs(d)<1e3).sum(),(abs(d)<2e4).sum()))
print(pd.DataFrame(G,columns=['n','pairs','gaps','lost']).to_string())
print(pd.DataFrame(H,columns=['run','z','w','n','after','before']).groupby(['z','w'])[['n','after','before']].sum().assign(a=lambda d:d.after/d.n,b=lambda d:d.before/d.n).round(3).to_string())
