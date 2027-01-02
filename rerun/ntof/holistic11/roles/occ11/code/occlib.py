"""occlib.py -- loads the occupancy runs of occ11 (ogas = charged tracks in a drift gap with their deltas, odet = counter deposits, 10 ns) with the weight per 7e12 protons."""
import sys,os,glob,re,numpy as np,pandas as pd,uproot
H='/media/ucla/work/ntof_pass2/'; U=H+'holistic11/occ11/'; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17',H+'holistic3/room',H+'holistic2/escale']; import ana
from ntof_calorimetry import scint_cal as sc
G='DBAC'; AW=dict(A=29.,B=37.,C=40.,D=40.); PT=dict(A=120.,B=142.,C=160.,D=137.)
DEC={'e0':(2,100),'e2':(100,1e3),'e3':(1e3,1e4),'e4':(1e4,1e5),'e5':(1e5,1e6),'e6':(1e6,1e7),'e7':(1e7,1e8),'e8':(1e8,1e9)}
S2=dict(g=('S2_beam.npy',22),x=('S2_rest.npy',0))
# arms 0..3 = D B A C: front face [mm] and u axis in the hall (x, z); w points outward
FF=np.array([[204.,15.5],[-204.,-15.75],[-16.35,204.5],[17.3,-204.5]]); UH=np.array([[0,-1],[0,1],[1,0],[-1,0]],float); WH=np.array([[1,0],[-1,0],[0,1],[0,-1]],float)
def npulse(s):
    if s in DEC: return ana.npulse(*DEC[s])
    f,p=S2[s]; r=np.load(H+'holistic3/room/src/'+f); k=(r['uz']>0)&(r['w']>0)&((r['pdg']==p) if p else True); E=r['E']*1e6; k&=(E>=1e4)&(E<1e9) if s=='g' else (E>=1e-3)&(E<2e9); return float(r['w'][k].sum())
def load(t,cols=None):
    """t: 'h' (3He) or 'n' (no target) -> gas, det tables; t in us"""
    N={}; Q=[]
    for f in sorted(glob.glob(U+f'out/{t}_*_clu.root')):
        tag=os.path.basename(f)[:-9]; s=tag.split('_')[1]; l=open(U+f'logs/{tag}.log').read(); n=int(re.search(r'score\): events (\d+)',l)[1]); N[s]=N.get(s,0)+n; Q.append((f,s))
    O={'ogas':[],'odet':[]}
    for i,(f,s) in enumerate(Q):
        r=uproot.open(f)
        for k in O:
            a=r[k].arrays(library='np'); d=pd.DataFrame({c:v for c,v in a.items() if v.ndim==1})
            for c,v in a.items():
                if v.ndim>1:
                    for j in range(v.shape[1]): d[f'{c}{j}']=v[:,j]
            d['f']=i; d['s']=s; d['W']=npulse(s)/N[s]*d.w; d['t']/=1e3; d=d[~((d.kind==2)&(d.Z==18)&(d.t>1000))]; O[k].append(d)     # slow (n,alpha) on "36Ar" do not exist
    return pd.concat(O['ogas'],ignore_index=True),pd.concat(O['odet'],ignore_index=True),N
def hall(g,k):       # end point k ('a','b') in hall coordinates x,y,z
    a=g.arm.to_numpy(); u,v,w=(g[f'{k}{j}'].to_numpy() for j in range(3)); return np.c_[FF[a,0]+UH[a,0]*u+WH[a,0]*w,v,FF[a,1]+UH[a,1]*u+WH[a,1]*w]
CA=np.array([-.061,1,.148]); CA/=np.linalg.norm(CA); C0=np.array([-14.61,-35.,-9.63])      # middle of the 3He gas (--capsule-pose)
def line(g):
    P,Q=hall(g,'a'),hall(g,'b'); d=Q-P; L=np.linalg.norm(d,axis=1); return P,d/np.maximum(L,1e-9)[:,None],L
def dca_axis(P,d):
    n=np.cross(d,CA); n/=np.maximum(np.linalg.norm(n,axis=1),1e-9)[:,None]; dc=np.abs(((P-C0)*n).sum(1)); r=P-C0; cd=d@CA; l=((r@CA)*cd-(r*d).sum(1))/(1-cd*cd); return dc,((P+l[:,None]*d-C0)@CA)
