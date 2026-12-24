"""quote.py <prefix> [Emin Emax]: triggers, tracked arms, same-chamber second tracks, at several trigger edges."""
import glob,sys,numpy as np,pandas as pd
def load(pre):
    n=0;L=[];C=[]
    for i,f in enumerate(sorted(glob.glob(f'g4/{pre}*.n'))): 
        n+=int(open(f).read()); l=pd.read_parquet(f[:-2]+'_lep.parquet'); c=pd.read_parquet(f[:-2]+'_scint.parquet'); l['eventID']+=i*10**8; c['eventID']+=i*10**8; L.append(l); C.append(c)
    return n,pd.concat(L),pd.concat(C)
def one(L,C,w,p,tan=.5):
    f=(C.wall>=w)&(C.plas>=p); ev=C[f].eventID.unique(); l=L[L.eventID.isin(ev)&(L.tu.abs()<tan)&(L.tv.abs()<tan)]
    k=l.groupby(['eventID','armID']).size(); o=l.groupby('eventID').armID.nunique()
    cl=l.groupby(['eventID','armID']).op.agg(lambda s:'conv' if (s=='conv').any() else 'eIoni' if (s=='eIoni').any() else 'other')[k>=2]
    a=f.groupby([C.eventID]).any(); return len(ev),len(k),int((k>=2).sum()),int((o>=2).sum()),dict(cl.value_counts())
if __name__=='__main__':
    n,L,C=load(sys.argv[1]); print(sys.argv[1],'events',n)
    for w,p in ((.2375,1.675),(.2375,3.0),(.285,3.2),(.285,3.6)):
        t,k,d,x,cl=one(L,C,w,p); print(f'wall>={w} plas>={p} MeV: triggers/event {t/n:.5f} tracked arms {k/n:.5f} ({k}) tracks/trigger/arm {k/4/t:.4f}  pairs {d} r2={100*d/k:.2f}+-{100*np.sqrt(d)/k:.2f}%  other-arm {x} {100*2*x/k/1:.2f}% (any other arm) {cl}')
