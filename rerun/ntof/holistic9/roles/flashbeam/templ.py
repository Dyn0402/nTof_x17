"""templ.py -- flash charge per proton from ALL pulses: least squares of the 1 Hz supply current on a pulse template (isolated pulses, epoch.py) placed at each pulse x its protons, plus a free base line every 120 s (linear between knots). -> templ.csv"""
import os,numpy as np,pandas as pd,scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from concurrent.futures import ProcessPoolExecutor
import epoch as X
T0=np.arange(-6,12.01,.5)[:-1]+.25; SH=dict(A=[.7,19.4,82.1,102.9,66.6,13.2,3.1,.8,.5,.2],B=[.5,15.9,62.6,74.,44.1,7.9,.9,.3,.2,.1],C=[.3,13.1,55.2,69.3,46.7,10.1,2.4,.7,.5,.2],D=[2.4,41.,199.7,281.5,202.4,64.9,20.6,6.6,1.8,.5])
tx=T0[10:20]; 
def one(a):
    run,sub=a
    try: d=pd.read_csv(f'{X.D}run_{run}/{sub}/hv_monitor.csv',usecols=['timestamp']+[c+k for c in X.CH.values() for k in(' imon',' vmon')])
    except Exception: return []
    if len(d)<300: return []
    t=pd.to_datetime(d.timestamp).dt.tz_localize('Europe/Zurich'); t=(t-pd.Timestamp('1970-01-01',tz='UTC')).dt.total_seconds().values; o=[]
    for ch,c in X.CH.items():
        I,V=d[c+' imon'].values*1000,d[c+' vmon'].values; ok=np.isfinite(I)&(abs(V-np.nanmedian(V))<1)
        if ok.sum()<300: continue
        tt,y=t[ok],I[ok]; h=np.array(SH[ch]); h=h/(h.sum()*.5); s=np.zeros(len(tt)); m=(X.PT>tt[0]-8)&(X.PT<tt[-1]+3)
        for p,v in zip(X.PT[m],X.PV[m]):
            i,j=np.searchsorted(tt,[p-1.5,p+4.5]); s[i:j]+=v*np.interp(tt[i:j]-p,tx,h,left=0,right=0)
        if m.sum()<30: continue
        n=max(int((tt[-1]-tt[0])/120),1)+1; z=(tt-tt[0])/(tt[-1]-tt[0])*(n-1)*.999999; k=z.astype(int); f=z-k
        B=sp.csr_matrix((np.r_[1-f,f],(np.r_[np.arange(len(tt))]*1 if 0 else np.r_[np.arange(len(tt)),np.arange(len(tt))],np.r_[k,k+1])),shape=(len(tt),n)); w=np.ones(len(tt))
        for _ in range(5):
            Wt=sp.diags(w); A=(B.T@Wt@B+1e-6*sp.eye(n)).tocsc(); bs=spsolve(A,B.T@(w*s)); by=spsolve(A,B.T@(w*y)); rs,ry=s-B@bs,y-B@by; q=(w*rs*ry).sum()/(w*rs*rs).sum(); r=ry-q*rs; sg=1.48*np.median(abs(r)); w=np.minimum(1,3*sg/np.maximum(abs(r),1e-9))
        g=np.array([(w[u]*rs[u]*r[u]).sum() for u in np.array_split(np.arange(len(tt)),40)]); e=np.sqrt((g**2).sum())/(w*rs*rs).sum()
        o.append(dict(run=run,subrun=sub,det=ch,t=(tt[0]+tt[-1])/2,npul=int(m.sum()),rate=m.sum()/(tt[-1]-tt[0]),qt=q,et=e,v=np.median(V[ok]),base=float((B@(by-q*bs)).mean()),dur=tt[-1]-tt[0]))
    return o
if __name__=='__main__':
    J=[(int(r[4:]),s) for r in os.listdir(X.D) if r[4:].isdigit() for s in os.listdir(X.D+r)]
    with ProcessPoolExecutor(3) as ex: O=pd.DataFrame([x for l in ex.map(one,J,chunksize=8) for x in l]); O.to_csv('templ.csv',index=False); print(len(O))
