"""global slope against the fitted speed w, per chamber and view: linear map from stage 3 (own fit)"""
import pandas as pd,numpy as np,glob; E=pd.read_parquet('ev.parquet'); A=[]
for r,g in E.groupby('run'): d=pd.read_parquet(f'../../stage3_r5/tracks_{r}.parquet',columns=['event_id','tag','arm','x_p0','x_w','y_w']); A.append(g.drop_duplicates(['event_id','tag','arm','x_p0']).merge(d,on=['event_id','tag','arm','x_p0']))
A=pd.concat(A); o=[]
for a,g in A.groupby('arm'):
    for p,t in (('x','tl'),('y','th')): q=g[np.isfinite(g[p+'_w'])]; b=np.polyfit(q[p+'_w'],q[t],1); r=q[t]-np.polyval(b,q[p+'_w']); print(a,p,b.round(3),'v eq',1/abs(b[0])*1e3,'68%% residual %.4f'%np.percentile(abs(r),68)); o.append((a,p,b[0],b[1]))
pd.DataFrame(o,columns=['arm','pl','a','b']).set_index(['arm','pl']).to_parquet('tmap.parquet')
