"""lib.py -- loaders shared by all calo scripts.  Data: trg/<run>.parquet (reduce_trg.py).  Sim: sim/<tag>_*.parquet (reduce_sim.py).  Energies in MeV on the muon anchor (C1 mV at the MIP / 3.455 MeV; wall wp/summary.json)."""
import numpy as np,pandas as pd,glob
C='/media/ucla/work/ntof_pass2/holistic/calo/'; ARM='ABCD'; SIM={0:3,1:1,2:0,3:2}   # Geant4 arm -> data arm index (D,B,A,C)
WT=np.array([29.,36.9,40.,41.]); PT=np.array([119.6,141.8,159.6,136.6]); W=np.array([92.77,120.,129.62,124.64]); K=np.array([[38.55,42.87],[50.,50.],[71.22,68.25],[45.64,58.01]])
RP=np.array([[.242,.218],[.18,.18],[.16,.222],[.131,.143]]); RW=np.array([.12,.16,.16,.18]); LB={0:0,2:0,3:0,1:0}  # data arm -> index of the bar that is Geant4's L
WR=['224615','224640','224674','224703']; OFF=['224678','224679','224680','224681','224682','224683','224684','224685','224686','224687']
def data(runs,ctl=0,cols=()):
    O=[]
    for r in runs:
        try: d=pd.read_parquet(C+f'trg/{r}.parquet',columns=['w%d'%i for i in range(1,9)]+['p1','p2','s1','s2','l','t','arm','ctl','bunch','run','key'],filters=[('ctl','==',ctl)])
        except FileNotFoundError: continue
        O.append(d)
    d=pd.concat(O,ignore_index=True); a=d.arm.to_numpy(); w=d[['w%d'%i for i in range(1,9)]].to_numpy(); g=np.where((w[:,::2]>0)&(w[:,1::2]>0),w[:,::2]+w[:,1::2],0)
    d['hw']=(g.max(1)>=WT[a])&(d[['p1','p2']].max(axis=1).to_numpy()>=PT[a]); 
    for i in range(4): d[f'E{i}']=(g[:,i]/W[a]).astype('f4')
    d['P1']=d.p1/K[a,0]; d['P2']=d.p2/K[a,1]; return d.drop(columns=['w%d'%i for i in range(1,9)])
def pulses(runs):
    B=pd.concat([pd.read_parquet(C+f'trg/{r}_b.parquet').assign(run=int(r)) for r in runs if glob.glob(C+f'trg/{r}_b.parquet')]); return B
def sim(tag,seed=1,rp=1.,ks=None,kw=1.,edge=1.):
    """smeared Geant4 rows; ks: plastic scale factor per (arm,bar) applied to the simulated energy (light yield as seen on the muon scale)"""
    fs=sorted(glob.glob(C+f'sim/{tag}_*.parquet')); d=pd.concat([pd.read_parquet(f) for f in fs],ignore_index=True); n=sum(pd.read_parquet(f,columns=['nsim']).nsim.iloc[0] for f in fs)
    g=np.random.default_rng(seed); a=d.arm.map(SIM).to_numpy(); d['arm']=a; lb=np.array([LB[i] for i in range(4)])[a]; pL,pR=d.pL.to_numpy(float),d.pR.to_numpy(float); p=np.stack([np.where(lb==0,pL,pR),np.where(lb==0,pR,pL)],1); d['T1'],d['T2']=p[:,0],p[:,1]
    ks=np.ones((4,2)) if ks is None else np.asarray(ks); p=p*ks[a]; r=RP[a]*rp; p=np.clip(p+g.normal(size=p.shape)*r*np.sqrt(p*3.455),0,None)
    G=d[['g0','g1','g2','g3']].to_numpy(float)*kw; G=np.clip(G+g.normal(size=G.shape)*RW[a][:,None]*np.sqrt(G*.47),0,None)
    d['hw']=(G.max(1)>=edge*WT[a]/W[a])&((p>=edge*PT[a][:,None]/K[a]).any(1)); d['P1'],d['P2']=p[:,0],p[:,1]
    for i in range(4): d[f'E{i}']=G[:,i].astype('f4')
    return d,n
def add(d):
    d['P']=np.maximum(d.P1,d.P2); d['Wm']=d[['E0','E1','E2','E3']].max(axis=1); d['ng']=(d[['E0','E1','E2','E3']]>=.285).sum(axis=1); d['bar']=np.where(d.P1>=d.P2,1,2); return d
