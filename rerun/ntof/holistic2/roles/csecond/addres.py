"""addres.py -- C's (or A's) measured misfit put on digitised tracks: for a digitised one-track event take a real event of the same chamber with a similar slope and t0 and a high pulse (peak >= 800 ADC, noise < 2 % of it), scale its residual map (data - fit, 17 strips x samples) to the pulse, add it on the fitted track."""
import numpy as np,pandas as pd,glob
O='/media/ucla/work/ntof_pass2/holistic2/csecond/'
class Res:
    def __init__(s,arm,lo=800):
        P,R=[],[]
        for f in sorted(glob.glob(O+f'res_{arm}_*.parquet')): p=pd.read_parquet(f); r=np.load(f.replace('.parquet','.npz'))['R']; m=((p.peak>=lo)&(p.peak<3300)&(p['sat']==0)&~p.resc.fillna(False).astype(bool)).to_numpy(); P.append(p[m]); R.append(r[m])
        ns=min(r.shape[2] for r in R); s.P=pd.concat(P,ignore_index=True); s.R=np.nan_to_num(np.concatenate([r[:,:,:ns] for r in R])); s.ns=ns
        s.g={p:np.where(s.P.plane==p)[0] for p in 'xy'}
    def add(s,W,pm,fit,rng):
        """W {x,y}: (512, ns); fit {x,y}: (p0, w, t0); returns the changed copy"""
        out={}
        for p in 'xy':
            w=W[p].copy(); p0,sl,t0=fit[p]; g=s.g[p]; q=s.P.iloc[g]; d=((q.w-sl)/.0008).to_numpy()**2+((q.t0-t0)/20).to_numpy()**2; k=np.argsort(d)[:15]; j=g[rng.choice(k)]
            o=np.argsort(np.where(np.isfinite(pm[p]),pm[p],1e9)); sp=pm[p][o]; i0=int(np.nanargmin(abs(np.where(np.isfinite(sp),sp,1e9)-p0))); lo,hi=max(i0-8,0),min(i0+9,512); pk=np.nanmax(w[o[max(i0-4,0):i0+5]]); f=pk/s.P.peak[j]; n=min(s.ns,w.shape[1]); w[o[lo:hi],:n]+=f*s.R[j][lo-i0+8:hi-i0+8,:n]; out[p]=w
        return out
