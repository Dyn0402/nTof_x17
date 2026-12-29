"""gainv.py -- run_161 (9 Aug, 90/10, 3He): only the resist voltage of chamber A was scanned (500-570 V), C stayed at 524.5 V. Relative gas gain of A from particle clusters in the hits, against the flash charge from the HV current.
Estimator: per event and view, clusters of neighbouring strips; charge = sum of hit integrals. The charge Q_r exceeded by a fixed number r of clusters per trigger scales with the gain and does not depend on the threshold as long as Q_r is above it."""
import uproot,numpy as np,pandas as pd,glob,os,sys
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
W=os.path.dirname(os.path.abspath(__file__))+'/'
FEU={'A':(3,4),'C':(7,8)}
def load(f):
    t=uproot.open(f)['hits']; e=t.arrays(['eventId','trigger_timestamp_ns','channel','amplitude','time_of_max','integral','saturated','feu'],library='np'); return e
def clusters(e,feu):
    m=e['feu']==feu; ev,ch,q,am,s=[e[k][m] for k in('eventId','channel','integral','amplitude','saturated')]; ev=ev.astype(np.int64); ch=ch.astype(np.int64)
    # DREAM channel order equals strip order inside a connector up to the connector map: neighbouring channels are neighbouring strips
    n=np.bincount(ev); busy=n[ev]>120           # flash ringing / common-mode events out
    k=~busy; ev,ch,q,am,s=ev[k],ch[k],q[k],am[k],s[k]; o=np.lexsort((ch,ev)); ev,ch,q,am,s=ev[o],ch[o],q[o],am[o],s[o]
    new=np.r_[True,(np.diff(ev)!=0)|(np.diff(ch)>2)|(ch[1:]//64!=ch[:-1]//64)]; c=np.cumsum(new)-1
    N=np.bincount(c); return pd.DataFrame(dict(ev=ev[new],n=N,q=np.bincount(c,q),amax=np.maximum.reduceat(am,np.flatnonzero(new)),sat=np.bincount(c,s)>0)),int((n>0).sum())
if __name__=='__main__':
    print(FEU); R=[]
    for f in sorted(glob.glob(W+'hits/*.root')):
        v=int(os.path.basename(f)[:3]); e=load(f); nt=len(np.unique(e['eventId']))
        for a in FEU:
            for i,feu in enumerate(FEU[a]):
                d,_=clusters(e,feu); d=d[(d.n>=3)&(d.n<=40)]; q=np.sort(d.q.to_numpy())[::-1]; r=dict(V=v,arm=a,view='xy'[i],trig=nt,ncl=len(q),sat=d.sat.mean())
                for x in(.003,.01,.02,.03,.05,.08): k=int(x*nt); r[f'Q{x}']=q[k] if k<len(q) else np.nan
                R.append(r)
    R=pd.DataFrame(R); R.to_csv(W+'gainv.csv',index=False); pd.set_option('display.width',220); print(R.sort_values(['arm','view','V']).round(3).to_string(index=False))
