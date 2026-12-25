import sys,numpy as np,pandas as pd
from busy import *
from marg import rel
for n in sys.argv[1:]:
    C=pd.read_parquet(f'cand/{n}.parquet'); E=pd.read_parquet(H0+f'match/slimev/{n}_events.parquet'); B=pd.read_parquet(f'pulses/{n}.bunches.parquet'); E=E[E.bunch.isin(B.bunch)]
    a=C.arm.to_numpy(); C=C[C.w>=1.3*WT[a]]; a=C.arm.to_numpy(); C['b']=np.where(C.p1>=C.p2,1,2); C['p']=np.maximum(C.p1,C.p2)/PT[a]; C['dt']=np.where(C.b==1,C.dt1,C.dt2); C=C[C.p>=1.3]; a=C.arm.to_numpy()
    k=C.bunch.to_numpy()*1e9+C.t.to_numpy()-times(n)[a]; D=np.sort(E.bunch.to_numpy()*1e9+np.maximum(E.t_pred_ns.to_numpy(),0)); F=rel(D,8.5,197,4,1172); j=np.searchsorted(D,k-500)-1; m=(k-F[np.maximum(j,0)])/1e3
    jj=np.clip(np.searchsorted(D,k),1,len(D)-1); h=np.minimum(np.abs(D[jj]-k),np.abs(D[jj-1]-k))<60; t=(k%1e9)/1e6
    for lo,hi in ((1.05,12),(12,74)):
        s=(m>20)&(t>=lo)&(t<hi)
        for i in range(4): print(n[:7],lo,hi,'ABCD'[i],[(int(x),round(h[q].mean(),2),int(q.sum())) for x in range(-60,60,8) for q in [s&(a==i)&(C.dt>=x)&(C.dt<x+8)] if q.sum()>5])
