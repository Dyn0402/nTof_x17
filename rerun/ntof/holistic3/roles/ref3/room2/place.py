"""place.py -- one region (or pair) of Geant4 scaled by ONE factor for all three targets, applied to its non-hydrogen (or all) captures. Observables per target: (a) bars-summed, 4 times x 4 energy groups; (b) hard counts per bar. Errors: stat, MC stat, 4 % response, 5 % linearity via scale nuisance, 10 % per target normalisation, 7 % flux."""
from dm import *; from scipy.optimize import nnls; np.set_printoptions(linewidth=200,precision=2,suppress=True)
EG=[(0,3),(3,8),(8,12),(12,18)]; isH=lambda x:(x['kind']==1)&(x['Z']==1); per3=list(RUN); g=lambda A:np.stack([A[...,a:b].sum(-1) for a,b in EG],-1)
D={};VD={};DS={};T={};V={}
for p in per3:
    d,v=data(p); D[p],VD[p]=g(d),g(v); DS[p]=(g(data(p,1.05)[0])-g(data(p,.95)[0]))/2
    for r in range(8):
        for h in(0,1): a,b=temp(p,lambda x:(x['reg']==r)&(isH(x)==bool(h)),nrep=3); T[p,r,h],V[p,r,h]=g(a),g(b)
    print(p,'H and rest factor per time window:',end=' ')
    for t in range(4):
        y=D[p].sum(0)[t]; A=np.array([sum(T[p,r,h] for r in range(8)).sum(0)[t] for h in(1,0)]); s=np.sqrt(VD[p].sum(0)[t]+(.04*y)**2+sum(V[p,r,h] for r in range(8) for h in(0,1)).sum(0)[t]*3); f=nnls((A/s).T,y/s)[0]; C=np.linalg.inv((A/s)@(A/s).T); print(f'{TW[t]:.1f}-{TW[t+1]:.1f} ms: {f[0]:.2f}+-{C[0,0]**.5:.2f}, {f[1]:.2f}+-{C[1,1]**.5:.2f}',end=' | ')
    print()
def vec(A,mode): return A.sum(0).ravel() if mode=='t' else A.sum((0,1)) if mode=='e' else np.r_[A.sum(0).ravel(),A[:,:,2:].sum((1,2))] 
def run(mode,cols,names,quiet=False,targets=per3,norm=.10):
    y=np.concatenate([vec(D[p],mode) for p in targets]); m0=np.concatenate([vec(sum(T[p,r,h] for r in range(8) for h in(0,1)),mode) for p in targets]); A=np.array([np.concatenate([vec(sum(T[p,r,h] for r,h in c),mode) for p in targets]) for c in cols]); vD=np.concatenate([vec(VD[p],mode) for p in targets]); ds=[np.concatenate([vec(DS[p],mode)*(p==q) for p in targets]) for q in targets]; n=len(y)//len(targets); f=np.zeros(len(cols))
    for _ in range(6):
        M=m0+f@A; vm=np.concatenate([vec(sum(V[p,r,h]*(1+sum(k for k,c in zip(f,cols) if (r,h) in c))**2 for r in range(8) for h in(0,1)),mode) for p in targets]); C=np.diag(vD+vm+(.04*M)**2)+.07**2*np.outer(M,M)
        for i,_q in enumerate(targets): u=np.zeros(len(y)); u[i*n:(i+1)*n]=M[i*n:(i+1)*n]*norm; C+=np.outer(u,u)+np.outer(ds[i],ds[i])*.4**2
        s=sum(ds); C+=np.outer(s,s)*.9**2; L=np.linalg.inv(np.linalg.cholesky(C)); f=nnls((L@A.T),L@(y-m0))[0]
    r=L@(y-m0-f@A); e=np.sqrt(np.diag(np.linalg.pinv((L@A.T).T@(L@A.T)))); M=m0+f@A; 
    if not quiet: print(f'  {names:42s}',' '.join(f'x{1+a:.1f}+-{b:.1f}' for a,b in zip(f,e)),'chi2 %.0f / %d'%(r@r,len(y)-len(cols)))
    return r@r,f,M,y
A0=lambda r:[(r,0)]; HOTS=[(REG[r]+' (not H)',[A0(r)]) for r in range(8)]
NEAR=[(r,0) for r in(1,2,3,4,5)]; CO=HOTS+[('plastic + liquid incl. H',[[(3,0),(3,1),(4,0),(4,1)]]),('set-up: chamber wall plastic liquid frame',[NEAR]),('set-up + floor',[NEAR+[(6,0)]]),('floor + hall',[[(6,0),(7,0)]]),('all not H',[[(r,0) for r in range(8)]]),('all',[[(r,h) for r in range(8) for h in(0,1)]]),('set-up | floor + hall',[NEAR,[(6,0),(7,0)]]),('target | set-up | floor + hall',[A0(0),NEAR,[(6,0),(7,0)]])]
for mode,t in(('e','4 energy groups'),('t','4 energies x 4 times'),('b','the same + hard counts of 8 bars')):
    print('---',t); print('  nothing: chi2 %.0f'%run(mode,[[(0,0)]],'',True)[0] if 0 else '',end=''); [run(mode,c,n) for n,c in CO]
print('--- hard counts per bar, data / Geant4 and shares by region (A1 A2 B1 B2 C1 C2 D1 D2)')
for p in per3:
    h=lambda A:A[:,:,2:].sum((1,2)); d=h(D[p]); m=h(sum(T[p,r,k] for r in range(8) for k in(0,1))); print(p,'data',d,'ratio',d/m, 'err',np.sqrt(h(sum(V[p,r,k] for r in range(8) for k in(0,1))))/m*d/m)
print('--- differences to no target, hard (3-8 MeV) and soft: data, G4, G4 by region')
for p in('B4C','3He'):
    for nm,s in(('soft',lambda A:A[...,0].sum()),('hard',lambda A:A[...,2:].sum())): print(p,nm,'data %.0f'%(s(D[p])-s(D['none'])),'G4 %.0f'%sum(s(T[p,r,k])-s(T['none',r,k]) for r in range(8) for k in(0,1)),{REG[r]:round(float(sum(s(T[p,r,k])-s(T['none',r,k]) for k in(0,1)))) for r in range(8)})
print('--- time share of hard counts: data, and Geant4 by region')
for p in per3:
    q=lambda A:A[:,:,2:].sum((0,2)); print(p,'data',q(D[p])/q(D[p]).sum(),{REG[r]:(q(T[p,r,0])/max(q(T[p,r,0]).sum(),1e-9)).round(2).tolist() for r in range(8)})
