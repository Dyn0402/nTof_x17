"""jointpose.py -- pose fit of the tracks with the side-dependent acceptance (azim_legs: a chamber sees its own side of the wrap twice as often), then the arm rates predicted at the SAME pose. Tracks: 33 points, 0.7 mm systematic. Arms: decays above 3.3 MeV, even runs, 5 % systematic each.
-> jointpose.csv. Argument 'plain' = without the acceptance weights."""
import sys,time; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor as PP
from sept26_prelim_analysis import capsule_b12_fit as F
PLAIN='plain' in sys.argv; KAP=.0055
L=pd.read_parquet('/media/dylan/data/x17/holistic2/yield/azim_legs.parquet',columns=['arm','s','phi']); G=pd.read_csv('/media/dylan/data/x17/holistic2/yield/b12_pose1225.csv').iloc[:,1:].to_numpy(); from azim import loc,POSE
def cel(s,ph): return (ph%360//15).astype(int)*7+np.clip(((s+35)//12).astype(int),0,6)
sl,_,pl=loc(G); g=np.bincount(cel(sl,pl),minlength=168)/len(G); ACC={a:np.bincount(cel(L.s.to_numpy()[m],L.phi.to_numpy()[m]),minlength=168)/1e7/np.maximum(g,1e-9)*(g>2e-4) for k,a in((2,'A'),(1,'B'),(3,'C'),(0,'D')) for m in [L.arm.to_numpy()==k]}
SN={a:v.reshape(24,7)/np.maximum(np.nanmean(np.where(v.reshape(24,7)>0,v.reshape(24,7),np.nan),0),1e-9) for a,v in ACC.items()}   # side factor at fixed height
s,p,q=F.wrap(); CEL=cel(s,np.degrees(np.arctan2(q,p))); src0=F.source; CUR=[None]
def source(*a):
    x,y,z,w=src0(*a); return x,y,z,(w if PLAIN or CUR[0] is None else w*SN[CUR[0]].ravel()[CEL])
toy0=F.toy
def toy(a,*k): CUR[0]=a; r=toy0(a,*k); CUR[0]=None; return r
F.source=source; F.toy=toy
def arms(r):
    _,_,_,w=src0(r['x_c'],-33.,r['z_c'],r['ax'],r['az'],r['x_c']+r['beam_dx'],r['z_c']+r['beam_dz']); w=w/w.sum(); x0,z0=-12.2,-5.7; f=dict(A=1+KAP*(r['z_c']-z0),C=1-KAP*(r['z_c']-z0),D=1+KAP*(r['x_c']-x0),B=1-KAP*(r['x_c']-x0)); return {a:(w@ACC[a][CEL])*f[a] for a in 'ABCD'}
def go(b): r=F.fit4((b,F.YC,1)); return r
if __name__=='__main__':
    A=pd.read_csv('arms2_right_tables.csv'); A=A[(A.bar=='arm')&(A.sel=='even')&(A.E.astype(str)=='3.3')].set_index('arm').N.to_dict(); base={a:g@ACC[a] for a in 'ABCD'}
    J=[(x,z) for x in(4,6,8,10,12,14) for z in(0,2,4,6,8)]
    with PP(2) as pool: R=pd.DataFrame(pool.map(go,J))
    O=[]
    for r in R.to_dict('records'):
        t=arms(r); N=np.array([A[a]*base[a]/t[a] for a in 'ABCD']); e=.05*N; w=1/e**2; m=(N*w).sum()/w.sum(); r.update(chi2_arms=(((N-m)/e)**2).sum(),N=m,bx=r['x_c']+r['beam_dx'],bz=r['z_c']+r['beam_dz'],**{'N_'+a:v for a,v in zip('ABCD',N)}); O.append(r)
    O=pd.DataFrame(O); O['tot']=O.chi2+O.chi2_arms; O.to_csv('jointpose_plain.csv' if PLAIN else 'jointpose.csv',index=False)
    for v in('chi2','chi2_arms','tot'): print(v); print(O.pivot(index='beam_dz',columns='beam_dx',values=v).round(1).to_string())
    print(O.sort_values('tot').head(8)[['beam_dx','beam_dz','chi2','chi2_arms','x_c','z_c','ax','az','bx','bz','N','N_A','N_B','N_C','N_D']].round(3).to_string())
