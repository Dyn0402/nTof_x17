"""wallcheck.py -- are the far tracks' directions real?  The wall group hit is compared with the group predicted by the measured line and by the line from the capsule through the same chamber point (lever 92.4 mm), when both predictions are > 12 mm from a group edge and differ. -> wallcheck.csv"""
import numpy as np,pandas as pd
R=[]
for a in 'ACD':
    d=pd.read_parquet(f'cache/base_{a}.parquet'); d=d[d.own&d.wboth&(d.ms<74)]; r=pd.read_parquet(f'cache/dir_{a}.parquet').drop_duplicates(['tag','event_id']); d=d.merge(r,on=['tag','event_id'],how='left'); d['xw']=d.x_local+92.4*d.tanx; n=d[d.s.abs()<30]
    c=np.polyfit(n.x_local,n.tanx,1); d['xc']=d.x_local+92.4*np.polyval(c,d.x_local); g=n.groupby('wg').xw.median().sort_values(); o=g.index.to_list(); e=[]
    for i in range(3):
        x=np.arange(g.iloc[i],g.iloc[i+1],2.); A,B=n.xw[n.wg==o[i]].to_numpy(),n.xw[n.wg==o[i+1]].to_numpy(); e.append(x[np.argmin([(A>v).sum()+(B<v).sum() for v in x])])
    e=np.array(e); f=lambda x:np.array(o)[np.digitize(x,e)]; m=lambda x:np.min(np.abs(x.to_numpy()[:,None]-e),1)
    d['gm'],d['gc']=f(d.xw),f(d.xc); ok=(m(d.xw)>12)&(m(d.xc)>12); print(a,'edges',e.round(0),'near tracks: right group',(d.gm==d.wg)[ok&(d.s.abs()<30)].mean().round(4))
    for l,h in((30,60),(60,100),(100,160),(160,400)):
        q=d[ok&(d.gm!=d.gc)&d.s.abs().between(l,h)&(d.owmv<8)]; M,C=(q.wg==q.gm),(q.wg==q.gc); R.append(dict(arm=a,s=f'{l}-{h}',n=len(q),measured=M.mean(),capsule=C.mean(),r_measured=q.r[M].mean(),r_capsule=q.r[C].mean(),e_cap=q.r[C].std()/max(C.sum(),1)**.5,q_ratio=q.q_total[C].median()/q.q_total[M].median(),chix=0))
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('wallcheck.csv',index=False)
