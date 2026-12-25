import glob,os,sys,numpy as np,pandas as pd
from busy import times,H0,PT,WT
P=[]
for f in sorted(glob.glob('cand/*.parquet')):
    n=os.path.basename(f)[:-8]; r=int(n.split('_')[1]); C=pd.read_parquet(f); E=pd.read_parquet(H0+f'match/slimev/{n}_events.parquet'); a=C.arm.to_numpy(); C['wr']=C.w/WT[a]; C['pr']=np.maximum(C.p1,C.p2)/PT[a]; C['bar']=np.where(C.p1>=C.p2,1,2); C['dt']=np.where(C.bar==1,C.dt1,C.dt2); C=C[(C.wr>1.15)&(C.pr>1.15)&C.dt.between(-22,26)&(C.t>25e6)&(C.t<74e6)]
    k=C.bunch.to_numpy()*1e9+C.t.to_numpy()-times(n)[C.arm.to_numpy()]; D=np.sort(E.bunch.to_numpy()*1e9+np.maximum(E.t_pred_ns.to_numpy(),0)); j=np.searchsorted(D,k-500)-1; C['fr']=(k-D[j])/1e3; jj=np.clip(np.searchsorted(D,k),1,len(D)-1); C['hit']=np.minimum(abs(D[jj]-k),abs(D[jj-1]-k))<60; C['run']=r; P.append(C[C.fr>300])
C=pd.concat(P); C.to_parquet('late_cand.parquet'); C['m']=~C.hit; print(C.groupby(['arm','g']).m.agg(['size','mean']).round(4).T.to_string()); print(C.groupby(['arm','bar','both']).m.agg(['size','mean']).round(4).T.to_string())
print(C.pivot_table(index='run',columns='arm',values='m').round(4).T.to_string())
print(C.groupby(['arm',np.digitize(C.wr,[1.3,1.6,2,3,5])]).m.mean().unstack().round(3)); print(C.groupby(['arm',np.digitize(C.pr,[1.3,1.6,2,3,5])]).m.mean().unstack().round(3))
