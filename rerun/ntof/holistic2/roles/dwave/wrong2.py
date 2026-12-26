import numpy as np,pandas as pd,s1
from wft import io as wio
pm=wio.strip_position_map(s1.cfgof('run_145','stat090_0000')); d=pd.read_parquet('wrong.parquet'); d=d[(d['mode']=='live')&d.pt&(d.ampn>=.25)]
for p,feu in (('x',1),('y',2)):
    r=[]
    for (run,sub,tag),g in d.groupby(['run','subrun','tag']):
        z=np.load(f'scan_v2/scan_{run}_{sub}_{tag}_{p}.npz'); ix={int(e):i for i,e in enumerate(z['ev'])}; bl=np.unpackbits(z['blocked'],axis=1).astype(bool)
        for i,e,p0,t in zip(g.index,g.event_id,g[p+'_p0'],g[p+'_tan_theta']): 
            w=np.abs(pm[feu]-(p0+14*t))<=14*abs(t)+2; r.append((run,tag,int(e),bl[ix[int(e)]][w].mean(),w.sum()))
    r=pd.DataFrame(r,columns=['run','tag','event_id',p+'bl',p+'nw']).drop_duplicates(['tag','event_id']); d=d.merge(r.drop(columns='run'),on=['tag','event_id'],how='left')
d['noise_y']=(d.ysout>d.ysin)&~d.ynone; d['noise_x']=(d.xsout>d.xsin)&~d.xnone
b=['12-18','18-20','20-22','22-24','24-26','26-30','30-76']; d['b']=pd.cut(d.ms,[12,18,20,22,24,26,30,76],labels=b)
for n,q in (('all',d),('cut',d[d.cut])): print(n);print(q.groupby('b',observed=True).agg(n=('ms','size'),none=('none','mean'),stronger_elsewhere_x=('noise_x','mean'),stronger_elsewhere_y=('noise_y','mean')).round(3))
q=d[d.ynone&d.ms.between(18,24)]; print('y nothing 18-24:',len(q)); print(q[['ybl','yn3','yn5','ymx','ysout','chi2dof_y','y_tan_theta','y_n_strips','cut','dca']].describe(percentiles=[.1,.5,.9]).round(2)); print('any channel > 5 sigma in column',(q.yn5>=1).mean(),'>15 sigma',(q.ymx>15).mean())
q=d[(d.noise_y|d.noise_x)&(d.ms>30)]; print(q[['xsin','xsout','ysin','ysout','xxout','yxout','x_p0','y_p0','n_cand_x']].head(12).round(1).to_string())
q=d[(d.noise_y|d.noise_x)&d.ms.between(18,24)]; print(q[['tag','event_id','xsin','xsout','ysin','ysout','xxout','yxout','x_p0','y_p0','dca','cut']].head(20).round(1).to_string())
