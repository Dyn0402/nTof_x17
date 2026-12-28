"""place2.py -- as place.py, with the floor source (edge neutrons) as an extra template of one common amplitude e (1 = room's prediction with lead), and relative residuals ln(d/m). Errors: stat, MC stat, u = uncorrelated model error per bin, linearity +-4.5 % common +-2 % per target, 10 % per target, 7 % flux."""
from dm import *; import dm; from scipy.optimize import least_squares; np.set_printoptions(linewidth=220,precision=2,suppress=True); import pickle,os
EG=[(0,3),(3,8),(8,12),(12,18)]; isH=lambda x:(x['kind']==1)&(x['Z']==1); per3=list(RUN); g=lambda A:np.stack([A[...,a:b].sum(-1) for a,b in EG],-1); D={};VD={};DS={};T={};V={}
for q,f in(('E_none','rn_no_ins'),('E_3He','rn_he_ins')): X[q]=dict(np.load(f'full_{f}.npz',allow_pickle=True))
X['E_B4C']=X['E_none']
for p in per3:
    d,v=data(p); D[p],VD[p]=g(d),g(v); DS[p]=(np.log(np.maximum(g(data(p,1.05)[0]),1e-3))-np.log(np.maximum(g(data(p,.95)[0]),1e-3)))/2
    for r in range(8):
        for h in(0,1):
            for s,pp in((0,p),(1,'E_'+p)): a,b=temp(pp,lambda x:(x['reg']==r)&(isH(x)==bool(h)),nrep=3); T[p,r,h,s],V[p,r,h,s]=g(a),g(b)
AL=[(r,h) for r in range(8) for h in(0,1)]
def vecs(A,mode): return dict(e=lambda:A.sum((0,1)),t=lambda:A.sum(0).ravel(),b=lambda:np.r_[A.sum(0).ravel(),A[:,:,2:].sum((1,2))])[mode]()
def run(mode,groups,names,u=.10,edge='free',targets=per3,quiet=False,zero=False):
    n=len(vecs(D[targets[0]],mode)); y=np.log(np.concatenate([vecs(D[p],mode) for p in targets])); vD=np.concatenate([vecs(VD[p],mode)/vecs(D[p],mode)**2 for p in targets])
    B0=np.concatenate([vecs(sum(T[p,r,h,0] for r,h in AL),mode) for p in targets]); B1=np.concatenate([vecs(sum(T[p,r,h,1] for r,h in AL),mode) for p in targets]); G0=[np.concatenate([vecs(sum(T[p,r,h,0] for r,h in c),mode) for p in targets]) for c in groups]; G1=[np.concatenate([vecs(sum(T[p,r,h,1] for r,h in c),mode) for p in targets]) for c in groups]
    def model(q):
        e=q[-1] if edge=='free' else edge; f=q[:len(groups)]; return B0+e*B1+sum(k*(a+e*b) for k,a,b in zip(f,G0,G1))
    q=np.r_[np.full(len(groups),5e-7 if zero else 1.),*( [[.8]] if edge=='free' else [])]
    ds=np.concatenate([vecs(DS[p]*D[p],mode)/vecs(D[p],mode) for p in targets])
    for _ in range(3):
        M=model(q); e=q[-1] if edge=='free' else edge; vm=np.concatenate([vecs(sum((V[p,r,h,0]+e*e*V[p,r,h,1])*(1+sum(k for k,c in zip(q,groups) if (r,h) in c))**2 for r,h in AL),mode) for p in targets])/M**2; C=np.diag(vD+vm+u*u)+.07**2+.9**2*np.outer(ds,ds)
        for i in range(len(targets)): w=np.zeros(len(y)); w[i*n:(i+1)*n]=1; C+=.1**2*np.outer(w,w)+(.4**2)*np.outer(w*ds,w*ds)
        L=np.linalg.inv(np.linalg.cholesky(C)); z=least_squares(lambda q:L@(y-np.log(np.maximum(model(q),1e-6))),q,bounds=(0,np.r_[np.full(len(groups),1e-6 if zero else np.inf),np.full(len(q)-len(groups),np.inf)])); q=z.x
    er=np.sqrt(np.diag(np.linalg.pinv(z.jac.T@z.jac))); c=2*z.cost
    if not quiet: print(f'  {names:40s}',' '.join(f'x{1+a:.1f}+-{b:.1f}' for a,b in zip(q[:len(groups)],er)),(f'edge {q[-1]:.1f}+-{er[-1]:.1f}' if edge=='free' else ''),'chi2 %.0f / %d'%(c,len(y)-len(q)))
    return c,q,model(q),np.exp(y),er
A0=lambda *r:[(k,0) for k in r]; NEAR=A0(1,2,3,4,5); CO=[('nothing',[[(0,0)]])]+[(REG[r],[A0(r)]) for r in range(8)]+[('set-up (chamber..frame)',[NEAR]),('set-up + floor',[NEAR+A0(6)]),('floor + hall',[A0(6,7)]),('all not H',[A0(*range(8))]),('set-up | floor + hall',[NEAR,A0(6,7)])]
if __name__=='__main__':
    for p in per3: s=lambda A:np.stack([A.sum(0)[:,0],A.sum(0)[:,2:].sum(1)]); print(p,'time windows, soft/hard: data',s(D[p]).round(0).tolist(),'G4',s(sum(T[p,r,h,0] for r,h in AL)).round(0).tolist(),'edge',s(sum(T[p,r,h,1] for r,h in AL)).round(0).tolist())
    for mode,u in(('e',.04),('t',.10),('b',.10)):
        for edge in((0.,1.) if mode=='e' else (0.,1.,'free')): print('--- mode',mode,'edge',edge,'bin error',u); [run(mode,c,n,u,edge,**(dict(zero=True) if n=='nothing' else {})) for n,c in CO]
    print('--- each target alone, energy x time, edge 1: factor'); 
    for n,c in CO[1:13]: print('  ',n.ljust(26),[(p,'x%.1f+-%.1f'%(1+r[1][0],r[4][0]),round(r[0])) for p in per3 for r in [run('t',c,n,.10,1.,[p],True) if sum(T[p,k,h,0].sum() for k,h in c[0])>5 else (0,[0],0,0,[0])]])
