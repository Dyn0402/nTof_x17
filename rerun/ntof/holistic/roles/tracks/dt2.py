"""dt2.py -- residual wall-plastic time of far tracks after a calibration on near tracks (per sub-run, wall channel, bar; linear in position and log amplitude)."""
import numpy as np,pandas as pd
d=pd.read_parquet('cache/dt1.parquet').dropna(subset=['pt']).reset_index(drop=True); d['dt']=d.wt-d.pt; d['yw']=d.y_local; 
out=[]
rng=np.random.default_rng(0)
for a in 'ACD':
    g=d[(d.arm==a)&(d.dt.abs()<30)].copy(); g['uw']=g.x_local+g.tanx*92.4; g['near']=g.s.abs()<30
    g['r']=np.nan
    for (w,p),q in g.groupby(['wn','pn']):
        n=q[q.near]
        if len(n)<800: continue
        X=lambda z:np.c_[np.ones(len(z)),z.yw/100,(z.yw/100)**2,z.uw/100,(z.uw/100)**2,np.log(z.wa/800),np.log(z.wa/800)**2,np.log(z.pa/6000),np.log(z.pa/6000)**2]
        off=n.groupby(['run','sub']).dt.median(); y=q.dt-pd.MultiIndex.from_frame(q[['run','sub']]).map(off).to_numpy(float); q=q.assign(y=y); n=q[q.near&q.y.notna()]
        k=np.ones(len(n),bool)
        for _ in range(6):
            c=np.linalg.lstsq(X(n)[k],n.y[k],rcond=None)[0]; r=n.y.to_numpy()-X(n)@c; s=1.4826*np.median(abs(r-np.median(r))); k=abs(r-np.median(r))<3*s
        g.loc[q.index,'r']=q.y.to_numpy()-X(q)@c
    g=g[g.r.abs()<6]
    def st(z): 
        m=z.r[(z.r-z.r.median()).abs()<4]; return f'{m.mean():+.3f} +- {m.std()/len(m)**.5:.3f} (n {len(m)}, median {z.r.median():+.3f}, s68 {(z.r.quantile(.84)-z.r.quantile(.16))/2:.2f})'
    print(a,'near',st(g[g.near])); 
    for lo,hi in ((30,40),(40,60),(60,100),(100,160),(160,400)):
        z=g[(g.s.abs()>=lo)&(g.s.abs()<hi)]; print(f'   |s| {lo}-{hi}:',st(z),' | plastic < 9000:',st(z[z.pa<9000]))
    z=g[g.s.abs()>60]; h,e=np.histogram(z.r,np.arange(-6,6.1,.25)); hn,_=np.histogram(g.r[g.near],e); np.savetxt(f'dt_{a}.csv',np.c_[e[:-1],h,hn],delimiter=',')
    g[['tag','ev','arm','ms','s','r','pa','wa']].to_parquet(f'cache/dt2_{a}.parquet')
