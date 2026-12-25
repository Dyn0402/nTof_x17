"""cand.py -- loose trigger candidates (wall group x plastic bars of the same arm) from pulses/, one row per wall-group pulse with any plastic >= 0.5 edge
within +-60 ns.  w = top+bottom sum [mV] (a missing end counts 0), p1/p2 = largest pulse of each bar within +-60 ns, dtp = plastic - wall [ns]. -> cand/<name>.parquet"""
import glob,os,json,numpy as np,pandas as pd
PT=np.array([112.,136.,151.,130.]); WT=np.array([26.,35.,38.,37.])
def key(b,t): return b.astype('f8')*1e9+t
for f in sorted(glob.glob('pulses/*.parquet')):
    if 'bunches' in f or not os.path.exists(f[:-8]+'.bunches.parquet'): continue
    o='cand/'+os.path.basename(f)
    if os.path.exists(o): continue
    d=pd.read_parquet(f); K=key(d.bunch.to_numpy(),d.t_ns.to_numpy()); det=d.det.to_numpy(); dn=d.detn.to_numpy(); mv=d.mV.to_numpy().astype('f8'); R=[]
    for i in range(4):
        pl={}
        for c in (1,2):
            m=(det==4+i)&(dn==c)&(mv>=.5*PT[i]); k=K[m]; s=np.argsort(k); pl[c]=(k[s],mv[m][s])
        for g in range(4):
            T=[]
            for c in (2*g+1,2*g+2):
                m=(det==i)&(dn==c); k=K[m]; s=np.argsort(k); T.append((k[s],mv[m][s]))
            (kx,ax),(ky,ay)=T
            if not len(kx) or not len(ky): continue
            j=np.clip(np.searchsorted(ky,kx),1,len(ky)-1); j=np.where(np.abs(ky[j]-kx)<np.abs(ky[j-1]-kx),j,j-1); ok=np.abs(ky[j]-kx)<30; used=np.zeros(len(ky),bool); used[j[ok]]=True
            t=np.r_[.5*(kx[ok]+ky[j[ok]]),kx[~ok],ky[~used]]; w=np.r_[ax[ok]+ay[j[ok]],ax[~ok],ay[~used]]; both=np.r_[np.ones(ok.sum(),bool),np.zeros((~ok).sum()+(~used).sum(),bool)]
            m=w>=.5*WT[i]; t,w,both=t[m],w[m],both[m]; q=dict(t=t,arm=np.full(len(t),i,'i1'),g=np.full(len(t),g,'i1'),w=w.astype('f4'),both=both); q['asym']=np.r_[(ax[ok]-ay[j[ok]])/(ax[ok]+ay[j[ok]]),np.ones((~ok).sum()),-np.ones((~used).sum())][m].astype('f4')
            for c in (1,2):
                pk,pa=pl[c]; lo=np.searchsorted(pk,t-60); hi=np.searchsorted(pk,t+60); am=np.zeros(len(t)); dt=np.full(len(t),np.nan)
                for s in range(0,int((hi-lo).max()) if len(t) else 0):
                    x=lo+s<hi; a=np.where(x,pa[np.minimum(lo+s,len(pa)-1)],0); b=a>am; am=np.where(b,a,am); dt=np.where(b,pk[np.minimum(lo+s,len(pa)-1)]-t,dt)
                q[f'p{c}']=am.astype('f4'); q[f'dt{c}']=dt.astype('f4')
            q=pd.DataFrame(q); R.append(q[(q.p1>0)|(q.p2>0)])
    R=pd.concat(R); R['bunch']=(R.t//1e9).astype('i4'); R['t']=R.t%1e9; R=R.sort_values(['bunch','t']).reset_index(drop=True); R.to_parquet(o,index=False); print(o,len(R),flush=True)
