import pandas as pd,numpy as np
pd.set_option('display.width',250,'display.max_rows',500)
D=pd.read_parquet('cache/hv.parquet').sort_values('t',kind='stable').reset_index(drop=True); s=D.t.astype('datetime64[ns]').astype('int64').to_numpy()/1e9; D['s']=s
g=D.groupby(['run','subrun'],observed=True).s.agg(['min','max','size']); print('gaps in the log inside a sub-run >5 s',(np.diff(s)[np.diff(s)>5]).size)
R=[]
for a in 'ABCD':
    for k,tol in (('dr',5),('rs',2)):
        v=D[f'{a}_{k}_vmon'].to_numpy(); v0=D[f'{a}_{k}_v0'].to_numpy(); p=D[f'{a}_{k}_power'].to_numpy(); med=np.nanmedian(v); 
        for lab,bad in (('low',(np.isfinite(v))&((np.abs(v-med)>tol)|(p==0))),('nan',~np.isfinite(v))):
            i=np.flatnonzero(bad); 
            if not len(i): continue
            for q in np.split(i,np.flatnonzero((np.diff(i)>1)|(np.diff(s[i])>10))+1): R.append((a,k,lab,D.run[q[0]],D.subrun[q[0]],D['prod'][q[0]],D.t[q[0]],D.t[q[-1]],len(q),np.nanmin(v[q]) if lab=='low' else np.nan,np.nanmax(v[q]) if lab=='low' else np.nan,p[q].min()))
R=pd.DataFrame(R,columns='arm ch kind run subrun prod t0 t1 n vmin vmax power'.split()); R['dur']=(R.t1-R.t0).dt.total_seconds()+1; R=R.merge(g.reset_index()[['run','subrun','min']],on=['run','subrun']); R['from_start']=R.t0.astype('datetime64[ns]').astype('int64')/1e9-R['min']; R.drop(columns='min').to_csv('hv_low_all.csv',index=False)
for z,x in R.groupby(['arm','ch','kind','prod']): print(z,len(x),'total s',x.dur.sum(),'dur q',x.dur.quantile([.5,.9,1]).tolist(),'n with from_start<60:',(x.from_start<60).sum())
print(R[(R.kind=='low')&(R.from_start>90)].drop(columns=['kind']).to_string())
x=R[(R.kind=='low')&(R.from_start<=90)]; print(x.groupby(['arm','ch','prod'])[['from_start','dur']].describe().T.to_string()[:5000])
