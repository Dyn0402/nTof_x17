import pandas as pd,numpy as np,glob,warnings; warnings.filterwarnings('ignore')
C=pd.read_parquet('late_cand.parquet');C['m']=~C.hit;C['t']/=1e6;C=C[(C.run>84)&(C.run<140)]
print(C.groupby(pd.cut(C.t,np.arange(25,32,.5))).m.agg(['size','mean']).round(3).T.to_string())
# amplitude spectrum and energies of missed vs hit after 30 ms
q=C[C.t>30]; 
for a in range(4):
    x=q[q.arm==a]; print('ABCD'[a],'missed w,p quartiles',np.percentile(x[x.m].wr,[25,50,75]).round(2),np.percentile(x[x.m].pr,[25,50,75]).round(2),'hit',np.percentile(x[~x.m].wr,[25,50,75]).round(2),np.percentile(x[~x.m].pr,[25,50,75]).round(2),'group share missed',x[x.m].g.value_counts(normalize=True).sort_index().round(2).tolist(),'hit',x[~x.m].g.value_counts(normalize=True).sort_index().round(2).tolist())
# rate of misses against time: flat (cosmic-like) or 12B-like?
m=C[C.m&(C.t>30)]; h=np.histogram(m.t,[30,38,46,54,62,74])[0]; a=np.histogram(q.t,[30,38,46,54,62,74])[0]; print('missed',h,'all',a,(h/a).round(3))
# multi arm among missed
C['key']=C.run*1e13+C.bunch*1e9+(C.t*1e6); C=C.sort_values('key'); k=C.key.to_numpy(); n=np.r_[np.diff(k)<60,False]|np.r_[False,np.diff(k)<60]; ar=C.arm.to_numpy(); print('multi: missed %.3f hit %.3f'%(n[C.m].mean(),n[~C.m].mean()))
s=C[C.t>30]; print(s.groupby('run').m.mean().round(4).to_dict())
g=s.groupby(['run','bunch']).m.agg(['sum','size']).reset_index()
for r in (118,135,130,86,88): x=g[g.run==r]; y=x['sum'].to_numpy(); print(r,'miss per 10 consecutive bunches',np.add.reduceat(y,np.arange(0,len(y),10)))
