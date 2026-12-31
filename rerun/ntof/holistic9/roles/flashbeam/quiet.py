"""quiet.py -- flash charge per proton with a base line from quiet samples only (last pulse > 3.2 s ago, next pulse > 1.2 s away): sum over samples of (current - base) x dt / protons. Base = running mean of the quiet samples (+-60 s for the leaky chambers). Second estimate: least squares on the pulse template without weights. -> templ.csv (columns qt, et, qls)
templ.py (robust weights) is WRONG: it treats the pulses as outliers at low rate."""
import os,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
import epoch as X
from templ import SH,tx
def one(a):
    run,sub=a
    try: d=pd.read_csv(f'{X.D}run_{run}/{sub}/hv_monitor.csv',usecols=['timestamp']+[c+k for c in X.CH.values() for k in(' imon',' vmon')])
    except Exception: return []
    if len(d)<300: return []
    t=pd.to_datetime(d.timestamp,format='%Y-%m-%d %H:%M:%S').dt.tz_localize('Europe/Zurich'); t=(t-pd.Timestamp('1970-01-01',tz='UTC')).dt.total_seconds().values; o=[]
    for ch,c in X.CH.items():
        I,V=d[c+' imon'].values*1000,d[c+' vmon'].values; ok=np.isfinite(I)&(abs(V-np.nanmedian(V))<1)
        if ok.sum()<300: continue
        tt,y=t[ok],I[ok]; i=np.clip(np.searchsorted(X.PT,tt,'right'),1,len(X.PT)-1); quiet=(tt-X.PT[i-1]>3.2)&(X.PT[i]-tt>1.2); nq=quiet.sum()
        if nq<30: continue
        cq,cs=np.r_[0,np.cumsum(quiet)],np.r_[0,np.cumsum(np.where(quiet,y,0))]; b=np.full(len(tt),np.nan)
        for H in (60,150,400,1e5):
            l,r=np.searchsorted(tt,tt-H),np.searchsorted(tt,tt+H); n=cq[r]-cq[l]; u=np.isnan(b)&(n>=8); b[u]=((cs[r]-cs[l])/np.maximum(n,1))[u]
        near=(tt-X.PT[i-1]<=3.2)|(X.PT[i]-tt<=1.2); m=(X.PT>tt[0]+.8)&(X.PT<tt[-1]-2.8); j=np.searchsorted(tt,X.PT[m]); j=np.clip(j,1,len(tt)-1); g=np.minimum(abs(tt[j]-X.PT[m]),abs(tt[j-1]-X.PT[m]))<1.2; pr=X.PV[m][g].sum()
        if g.sum()<30: continue
        z=(y-b)*np.minimum(np.gradient(tt),2.); e0=z*near; q=e0.sum()/pr; bl=np.array([(v[0].sum(),v[1]) for v in zip(np.array_split(e0-q*0,40),range(40))])[:,0]
        s=np.zeros(len(tt)); h=np.array(SH[ch]); h=h/(h.sum()*.5)
        for p,v in zip(X.PT[(X.PT>tt[0]-4)&(X.PT<tt[-1]+2)],X.PV[(X.PT>tt[0]-4)&(X.PT<tt[-1]+2)]): a0,a1=np.searchsorted(tt,[p-1.5,p+4.5]); s[a0:a1]+=v*np.interp(tt[a0:a1]-p,tx,h,left=0,right=0)
        ql=(s*(y-b)).sum()/(s*s).sum(); fr=z[quiet].std()*np.sqrt(near.sum()*(1+near.sum()/nq))
        o.append(dict(run=run,subrun=sub,det=ch,t=(tt[0]+tt[-1])/2,npul=int(g.sum()),nq=int(nq),qt=q,et=fr/pr,qls=ql,v=np.median(V[ok]),base=np.nanmean(b)))
    return o
if __name__=='__main__':
    J=[(int(r[4:]),s) for r in os.listdir(X.D) if r[4:].isdigit() for s in os.listdir(X.D+r)]
    with ProcessPoolExecutor(3) as ex: O=pd.DataFrame([x for l in ex.map(one,J,chunksize=8) for x in l]); O.to_csv('templ.csv',index=False); print(len(O)); print((O[O.run>74].qls/O[O.run>74].qt).groupby(O.det).quantile([.16,.5,.84]).unstack().round(3).to_string())
