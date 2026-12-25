"""thru_sim.py -- how often does Geant4 (12B in the CFRP, 1e7 decays) give one electron line through chambers A and C (or B and D), >= 20 mm in both gaps, |tan| < 0.5, one of the arms triggered?  Per triggered tracked arm-event, against the data."""
import glob,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor as PP
C=['event','arm','w_min','w_max','px0','py0','pz0','gx0','gy0','gz0','u0','v0','w0','wall_bar_eV','plas_bar_eV','ke0']
def one(f):
    d=pd.read_parquet(f,columns=C); d=d[(d.w_max-d.w_min)>=20]; d['trig']=(d.wall_bar_eV>=.285e6)&(d.plas_bar_eV>=3.2e6)
    ax=np.where(d.arm>=2,'z','x'); pn=np.where(d.arm>=2,d.pz0,d.px0); pt=np.where(d.arm>=2,d.px0,d.pz0); d['tu']=pt/pn; d['tv']=d.py0/pn; d=d[(d.tu.abs()<.5)&(d.tv.abs()<.5)]
    n1=d[d.trig].drop_duplicates(['event','arm']); r=[]
    for a,b in ((2,3),(0,1)):
        m=d[d.arm==a].merge(d[d.arm==b],on='event',suffixes=('a','b')); 
        if len(m)==0: continue
        L=m.gz0b-m.gz0a if a==2 else m.gx0b-m.gx0a; Q=(m.gx0a,m.gx0b) if a==2 else (m.gz0a,m.gz0b); mx=Q[0]+m.tua*L-Q[1]; my=m.gy0a+m.tva*L-m.gy0b
        un=1 if abs(L).median()>100 else 10
        m['col']=((mx*un).abs()<60)&((my*un).abs()<60)&((m.tua-m.tub).abs()<.2)&((m.tva-m.tvb).abs()<.25); m['any']=True; m['pr']=a; r.append(m[(m.triga|m.trigb)][['event','col','pr','ke0a','ke0b']].assign(f=f))
    return len(n1[n1.arm>=2]),len(n1[n1.arm<2]),pd.concat(r) if r else None
if __name__=='__main__':
    F=sorted(glob.glob('/media/ucla/work/ntof_pass2/g4lib2/parts_b12/*.parquet'))
    with PP(2) as p: R=list(p.map(one,F,chunksize=30))
    n=sum(x[0] for x in R),sum(x[1] for x in R); T=pd.concat([x[2] for x in R if x[2] is not None]); print('triggered tracked arms A+C, B+D',n)
    for pr,k in ((2,0),(0,1)): t=T[T.pr==pr]; print('pair',pr,'events with tracks in both',t.drop_duplicates(['f','event']).shape[0],'collinear',t[t.col].drop_duplicates(['f','event']).shape[0],'per tracked arm',t[t.col].drop_duplicates(['f','event']).shape[0]/n[k])
