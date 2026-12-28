"""share.py -- share of the slow beam that the boron absorbs, per wall channel end (32): spectrum B4C = n0*none-like background + share x Geant4 11.4.3 (478 keV gammas from the lower face of the disc, no Geant4 capture physics) x 0.94 x neutrons. Free scale and resolution per end; background = none + h (3He - none). -> f/share.csv"""
import sys,glob,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/fastdata'); F='/media/ucla/work/ntof_pass2/holistic3/fastdata/f/'
from scipy.optimize import minimize
from ntof_calorimetry import scint_cal as S
def load(rs):
    H={};q=0
    for r in rs:
        z=np.load(f'/media/ucla/work/ntof_pass2/holistic/early/d/e_{r}.npz'); q+=z['bunches'][:,1].sum()/7e12
        for k in z.files:
            if k.startswith('H_WAL'): H[k]=H.get(k,0)+z[k].sum(0)
    return H,q,z['TE'],z['AE']
B,qB,TE,AE=load([224450,224451,224452,224453,224454]); T,qT,_,_=load([224456,224457,224462,224464,224467]); N,qN,_,_=load([224345,224347,224349,224353])
from ear2_beam import flux
n,e=flux.per_pulse(); cum=np.r_[0,np.cumsum(n)]
def nbeam(t0,t1,Lf=19.6-.24): E=lambda t:(Lf/13831.6/(t*1e-3))**2; f=lambda x:np.interp(np.log(x),np.log(np.maximum(e,1e-9)),cum); return f(E(t0))-f(E(t1))
G4={'D':0,'B':1,'A':2,'C':3}; rng=np.random.default_rng(2)
def mc(tag): d=np.fromfile(F+f'sim/{tag}_light.f32','f4').reshape(-1,29); return d,int(open(F+f'sim/{tag}_n.txt').read())
def fit(tag,i0,i1,lo=.13,hi=.42,bg='mix'):
    d,nm=mc(tag); W=nbeam(TE[i0],TE[i1])*.94/nm; O=[]
    for a in 'ABCD':
        m=d[d[:,1]==G4[a]]
        for g in range(4):
            for end in(1,2):
                E0=m[:,17+3*g]; lam=S.W.lam_mm[f'{a}{g+1}']; x=E0*.5*np.exp((1 if end==1 else -1)*np.where(E0>0,m[:,19+3*g]/np.maximum(E0,1e-6),0)/lam); x=np.repeat(x[x>.01],4); z=rng.standard_normal(len(x)); k0=f'H_WAL{a}{2*g+end}'; K=S.W.k[f'{a}{g+1}']
                b,o,h=(H[k0][i0:i1].sum(0)/q for H,q in((B,qB),(N,qN),(T,qT))); v=b/qB+o/qN+.1*h/qT+(.02*b)**2+1
                def mod(p): k,r=np.exp(p); return np.histogram(x*k*(1+r*z/np.sqrt(np.maximum(x,.03)/.15)),AE)[0]*W/4
                def chi(p,full=0):
                    s,r=np.exp(p)
                    if not .65*K<s<1.35*K or not .03<r<.45: return 1e9 if not full else(np.nan,)*5
                    u=(AE[:-1]>=s*lo/2)&(AE[1:]<=s*hi/2)&(AE[:-1]>4.5); M=[mod(p)]; y=b-o
                    if bg=='mix': M.append(h-o)
                    M=np.stack(M,1)[u]; w=1/v[u]; C=np.linalg.pinv((M*w[:,None]).T@M); c=C@((M*w[:,None]).T@y[u]); q=((y[u]-M@c)**2*w).sum(); return (c[0],C[0,0]**.5,c[-1] if bg=='mix' else 0,q,u.sum()) if full else q
                best=min((minimize(chi,[np.log(s),np.log(.15)],method='Nelder-Mead',options=dict(maxiter=90)) for s in(.8*K,K,1.2*K)),key=lambda q:q.fun); r=chi(best.x,1); O.append(dict(tag=tag,ch=f'{a}{g+1}.{end}',arm=a,k=np.exp(best.x[0]),res=np.exp(best.x[1]),share=r[0],es=r[1],h=r[2],chi2=r[3],nb=r[4],bg=bg,lo=lo))
    return pd.DataFrame(O)
if __name__=='__main__':
    print('beam neutrons 1-19.9 ms',nbeam(.99,19.9)); i,j=np.searchsorted(TE,[.99,19.9]); R=[]
    for tag in sys.argv[1:]:
        for bg in('mix','none'):
            r=fit(tag,i,j,bg=bg); R.append(r); print(tag,bg,'share median %.3f mean %.3f rms %.3f; per arm'%(r.share.median(),r.share.mean(),r.share.std()),r.groupby('arm').share.median().round(3).to_dict(),'scale',r.groupby('arm').k.median().round(0).to_dict(),'chi2/bin %.1f'%(r.chi2/r.nb).median(),'h %.2f'%r.h.median())
    pd.concat(R).to_csv(F+'share.csv',index=False)
