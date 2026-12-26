"""wallcheck2.py -- baseline of wallcheck.py for particles of KNOWN direction: A-C crossers with tracks in both chambers, |line miss| > 60 mm.  Exit arm = outward, entry arm = inward.  Also charge.  Then the single far tracks are a mix of inward real, outward real, outward wrong-angle capsule tracks."""
import numpy as np,pandas as pd
J=pd.read_parquet('cache/cross.parquet'); J=J[J.cross]; R=[]
for a,ed in (('A',(-116,-7,98)),('C',(-117,-6,101))):
    d=pd.read_parquet(f'cache/base_{a}.parquet'); d=d[d.own&d.wboth&(d.ms<74)]; n=d[d.s.abs()<30]; c=np.polyfit(n.x_local,n.tanx,1); e=np.array(ed); g=n.assign(xw=n.x_local+92.4*n.tanx).groupby('wg').xw.median().sort_values(); o=np.array(g.index); m=lambda x:np.min(np.abs(x.to_numpy()[:,None]-e),1); f=lambda x:o[np.digitize(x,e)]
    d['ch']=d.q_total/np.sqrt(1+d.tanx**2+d.tany**2); med=d.ch[d.s.abs()<30].median()
    z=J[['tag','event_id','T','sl']]; q=d.merge(z,on=['tag','event_id'],how='left'); sg=1 if a=='A' else -1; q['cl']=np.where(q['T'].notna()&(q['T']*sg>.6)&(q.sl.abs()>40),'exit',np.where(q['T'].notna()&(q['T']*sg<-.6)&(q.sl.abs()>40),'entry',np.where(q['T'].isna()&(q.owmv<8),'single','-'))); q['xm'],q['xc']=q.x_local+92.4*q.tanx,q.x_local+92.4*np.polyval(c,q.x_local); q['gm'],q['gc']=f(q.xm),f(q.xc); q['D']=(q.gm!=q.gc)&(m(q.xm)>12)&(m(q.xc)>12)
    for cl in('exit','entry','single'):
        for l,h in((60,100),(100,400)):
            k=(q.cl==cl)&q.s.abs().between(l,h); w=q[k&q.D]; R.append(dict(arm=a,cls=cl,s=f'{l}-{h}',n=k.sum(),nD=len(w),measured=(w.wg==w.gm).mean(),capsule=(w.wg==w.gc).mean(),e=(.25/max(len(w),1))**.5,charge=q.ch[k].median()/med,charge_cap=w.ch[w.wg==w.gc].median()/med,charge_meas=w.ch[w.wg==w.gm].median()/med))
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('wallcheck2.csv',index=False)
