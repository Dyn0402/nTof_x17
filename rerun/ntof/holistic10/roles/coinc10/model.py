"""model.py -- partner pulses per tag from the response table (resp.py) and measured cascades (lev.py): bilinear sums over photon pairs of one capture, per point. share(el,cls) ; explained mix."""
import numpy as np,pandas as pd,os,pickle; from resp import PE,NJ,NK,OPPS; from coin import EB,WB; import lev
NP=len(EB)-1; REL=np.array([[[a!=b and (OPPS[a]==b)==bool(r) for r in(0,1)] for b in range(4)] for a in range(4)],float)   # [tag arm, partner arm, rel]
def spec(z,N=60000):
    """C1[j] photons per capture, C2[j,k] ordered pairs; z number = measured cascade; ('G',z) Geant4 11.4 list; ('1',E) one photon of E MeV"""
    f='cas.pkl'; C=pickle.load(open(f,'rb')) if os.path.exists(f) else {}
    if z in C: return C[z]
    r=np.random.default_rng(5)
    if isinstance(z,tuple) and z[0]=='1': L=[np.array([z[1]])]*1
    elif isinstance(z,tuple): L=lev.g4(z[1])
    else: L=lev.cascades(int(z),N,r)
    n=np.array([len(c) for c in L]); e=np.concatenate(L); i=np.repeat(np.arange(len(L)),n); j=np.floor((e-.5)/.25).astype(int); k=(j>=0)&(j<NJ); i,j=i[k],j[k]; M=np.zeros((len(L),NJ),'f4'); np.add.at(M,(i,j),1); c1=M.mean(0); c2=(M.T@M).astype(float)/len(L)-np.diag(c1); C[z]=(c1.astype(float),c2); pickle.dump(C,open(f,'wb')); return C[z]
class Model:
    def __init__(s,tg='3he'):
        q=np.load(f'resp_{tg}.npz'); s.T,s.P,s.S=q['T'],q['P'],q['S']; s.pt=pd.read_parquet(f'points_{tg}.parquet'); s.w=s.pt.w.to_numpy(); s.Tt=s.T.mean(0).sum(2)
        # PR[h,pt,j,a,rel,k]: partner mean for a tag in arm a
        s.PR=np.einsum('hpjbk,abr->hpjark',s.P,REL)
    def per_point(s,z):
        """tags per capture [pt], partners per capture [pt,rel,k] from other photons, and from the same photon"""
        c1,c2=spec(z); n=s.Tt@c1; A=.5*sum(np.einsum('pja,jk->pka',s.T[h],c2)[:,:,:,None,None]*s.PR[1-h] for h in(0,1)); return n,A.sum((1,2)),np.einsum('pjrk,j->prk',s.S,c1)
    def mix(s,zs,sel,w=None):
        """zs: element per point (array) or one element"""
        m=np.flatnonzero(sel); w=(s.w if w is None else w)[m]; n=np.zeros(len(m)); B=np.zeros((len(m),2,NK)); S=B.copy(); one=not isinstance(zs,np.ndarray)
        for z in ([zs] if one else dict.fromkeys(zs[m])): q=np.ones(len(m),bool) if one else zs[m]==z; a,b,c=s.per_point(z); n[q],B[q],S[q]=a[m][q],b[m][q],c[m][q]
        return w*n,w[:,None,None]*B,w[:,None,None]*S
def shares(n,B,nb=200,seed=0):
    """share and bootstrap over points"""
    r=np.random.default_rng(seed); i=r.integers(0,len(n),(nb,len(n))); x=B.sum(0)/n.sum(); b=np.array([B[k].sum(0)/n[k].sum() for k in i]); return x,b
GR={'P nb >.5':(0,slice(1,NP)),'P op >.5':(1,slice(1,NP)),'P nb >.8':(0,slice(2,NP)),'P op >.8':(1,slice(2,NP)),'W nb >.3':(0,slice(NP+1,NK)),'W op >.3':(1,slice(NP+1,NK)),'W nb >.5':(0,slice(NP+2,NK)),'W op >.5':(1,slice(NP+2,NK))}
def groups(x): return {g:x[...,r,k].sum(-1) for g,(r,k) in GR.items()}
