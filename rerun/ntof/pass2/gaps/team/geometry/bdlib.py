"""D lines with everything needed for free-alignment fits. table(): one row per B-D line and view info."""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
R=Path('/home/dylan/PycharmProjects/nTof_x17'); sys.path[:0]=[str(R),str(R/'rerun/ntof/pass2/gaps')]
W=Path('/media/ucla/work'); KW={'x':.854,'y':.872}; HERE=Path(__file__).parent
def table():
    c=HERE/'bd_table.parquet'
    if c.exists(): return pd.read_parquet(c)
    L=pd.read_parquet(W/'ntof_pass2/d239/lines/bd_lines.parquet'); L['r']=L.run.astype(str).str.replace('run_','').astype(int)
    vt=pd.read_parquet(W/'ntof_pass1/vt/vt_smooth.parquet'); vt=vt[vt.arm=='D'].set_index(['run','subrun','tag']); out=[]
    for (r,s,t),g in L.groupby(['r','subrun','tag']):
        f=W/f'ntof_pass1/vt_npz/run_{r}/{s}/vt_run_{r}_{s}_{t}_D.npz'
        if not f.exists() or (r,s,t) not in vt.index: continue
        z=np.load(f); d=pd.DataFrame({'event_id':z['eid']})
        for p in 'xy':
            for k in ('nsig','ncl','rms','sat','tan_pass'): d[f'{p}_{k}']=z[f'{p}_{k}']
        d['i']=np.arange(len(d)); d['v_t']=vt.loc[(r,s,t)].v_fit; d['v_b']=vt.loc[(r,s,t)].v_bundle
        out.append(g.merge(d,on='event_id',how='inner'))
    T=pd.concat(out,ignore_index=True)
    # s = strip speed over true-tangent units: signed so that it is >0 against j. strip speed [um/ns] = kw tan_pass v_b
    for p,g in (('x','z'),('y','y')): T[f'w_{p}']=KW[p]*T[f'{p}_tan_pass']*T.v_b
    T.to_parquet(c); return T
def good(T,p): return ~T[f'{p}_sat'].astype(bool)&(T[f'{p}_nsig']>=5)&(T[f'{p}_ncl']==1)
def rob(X,y,n=6,c=3.):
    """robust LSQ (iterated 3 MAD clip)"""
    m=np.ones(len(y),bool)
    for _ in range(n):
        b=np.linalg.lstsq(X[m],y[m],rcond=None)[0]; r=y-X@b; s=1.4826*np.median(np.abs(r[m]-np.median(r[m]))); m=np.abs(r)<c*s
    return b,m,s
def boot(X,y,n=100,seed=0):
    g=np.random.default_rng(seed); b,m,s=rob(X,y); B=[]
    for _ in range(n): i=g.integers(0,len(y),len(y)); B.append(rob(X[i],y[i])[0])
    return b,np.std(B,0),m,s
