"""wallcheck.py -- independent check of B's corrected angle with the SiPM wall behind it (four bar groups, lever ~92 mm from the mesh reference): right group? ; and for tracks whose measured line and capsule line predict different groups, which one is hit?  A, C with the same code as references. Late (>= 25 ms) own-wall tracks -> wallcheck.csv"""
import numpy as np,pandas as pd
T=pd.read_parquet('../../holistic/match/trk_late.parquet',columns=['tag','event_id','arm','t_since_flash_ns']+[f'{k}_{a}' for a in 'ABC' for k in('wg','wboth')]); T['tag']=T.tag.astype(str); R=[]
def go(d,x0,lab,edges=None):
    d=d.copy(); d['xw']=d.x+92.4*d.t; d['xc']=d.x+92.4*(d.x-x0)/239.1
    if edges is None:
        n=d[(d.xw-d.xc).abs()<15]; g=n.groupby('wg').xw.median().sort_values(); o=g.index.to_list(); e=[]
        for i in range(len(o)-1):
            x=np.arange(g.iloc[i],g.iloc[i+1],2.); A,B=n.xw[n.wg==o[i]].to_numpy(),n.xw[n.wg==o[i+1]].to_numpy(); e.append(x[np.argmin([(A>v).sum()+(B<v).sum() for v in x])])
        edges=(np.array(o),np.array(e))
    o,e=edges; f=lambda x:o[np.digitize(x,e)]; m=lambda x:np.min(np.abs(x.to_numpy()[:,None]-e),1); d['gm'],d['gc']=f(d.xw),f(d.xc); ok=(m(d.xw)>12)&(m(d.xc)>12); q=d[ok&(d.gm!=d.gc)]
    M,C=(q.wg==q.gm).mean(),(q.wg==q.gc).mean(); R.append(dict(sample=lab,n=len(d),right_group=(d.gm==d.wg)[ok].mean(),n_differ=len(q),measured_hit=M,e=(M*(1-M)/max(len(q),1))**.5,capsule_hit=C)); return edges
for a,x0 in (('A',5.),('C',28.)):
    t=T[(T.arm==a)&T['wboth_'+a].fillna(False).astype(bool)&(T.t_since_flash_ns>25e6)]; t=t[~t.duplicated(['tag','event_id'],keep=False)]; d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=['tag','ev','ms','x_local','tanx'],filters=[('ms','>=',25)]); d=d[~d.duplicated(['tag','ev'],keep=False)]
    d=d.merge(t[['tag','event_id','wg_'+a]],left_on=['tag','ev'],right_on=['tag','event_id']).rename(columns={'x_local':'x','tanx':'t','wg_'+a:'wg'}); d=d[np.isfinite(d.t)&np.isfinite(d.x)&d.wg.notna()]; go(d,x0,a)
import glob
b=pd.read_parquet('cache/bc.parquet',columns=['run','sub','tag','ev','ms','x_local','tx','v','test','coinc_B'],filters=[('ms','>=',25),('coinc_B','==',True)]); b=b[~b.duplicated(['tag','ev'],keep=False)]; b['sub']=b['sub'].astype(str); K=[]
for (r,u),g in b.groupby(['run','sub']):
    f=f'../../holistic/match/flags3/run_{r}_{u}.parquet'
    try: k=pd.read_parquet(f,columns=['eventId','arm','wg_B','wboth_B'])
    except Exception: continue
    k=k[k.wboth_B&(k.wg_B>=0)].drop_duplicates('eventId',keep=False); K.append(g.merge(k[['eventId','wg_B']],left_on='ev',right_on='eventId'))
b=pd.concat(K).rename(columns=dict(x_local='x',tx='t',wg_B='wg')); print('B tracks with a wall group',len(b)); e=go(b[(b.v>14)],14.,'B v>14 all'); print(e)
for lo,hi in ((24,40),(14,24),(8,14),(5,8),(3,5),(0,3)): go(b[b.test&(b.v>=lo)&(b.v<hi)],14.,f'B test v {lo}-{hi}',e)
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('wallcheck.csv',index=False)
