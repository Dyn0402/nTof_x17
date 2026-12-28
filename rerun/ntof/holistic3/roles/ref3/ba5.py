"""Bundle adjustment: per photo pose + principal point (prior sigma SPP px), one f, k1,k2 with prior. Mirror images dropped. Clicked corners added (weight = sigma 2 px)."""
import sys,json,numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Ro
W,HH=3000,4000; CC=np.array([W/2,HH/2]); FP=2784.
def dist(k,r2): return 1+k[0]*r2+k[1]*r2**2
def proj(c,pp,f,k,X):
    q=np.einsum('nij,nj->ni',Ro.from_rotvec(c[:,:3]).as_matrix(),X-c[:,3:]); x=q[:,:2]/q[:,2:]; return CC+pp+f*dist(k,(x**2).sum(1))[:,None]*x,q[:,2]
def rays(c,pp,f,k,uv):
    x=(uv-CC-pp)/f; y=x.copy()
    for _ in range(8): y=x/dist(k,(y**2).sum(1))[:,None]
    d=np.einsum('nj,njk->nk',np.c_[y,np.ones(len(y))],Ro.from_rotvec(c[:,:3]).as_matrix()); return d/np.linalg.norm(d,axis=1)[:,None]
def triall(cam,T):
    c,pp,f,k=cam; a=np.array([o[0] for t in T for o in t]); uv=np.array([o[1:] for t in T for o in t],float); j=np.array([i for i,t in enumerate(T) for o in t])
    d=rays(c[a],pp[a],f,k,uv); M=np.eye(3)-np.einsum('ni,nj->nij',d,d); A=np.zeros((len(T),3,3)); b=np.zeros((len(T),3)); np.add.at(A,j,M); np.add.at(b,j,np.einsum('nij,nj->ni',M,c[a,3:]))
    return np.array([np.linalg.lstsq(p,q,rcond=None)[0] for p,q in zip(A,b)]),a,uv,j
def solve(cam,T,sig,fs,SPP=25.,SK=0.02,loss='soft_l1',it=40,SF=0.02):
    c,pp,f,k=cam; n=len(c); X,a,uv,j=triall(cam,T); s=np.array([sig[i] for i,t in enumerate(T) for o in t]); G=c.copy(); nc=8*n+3
    x0=np.r_[c.ravel(),pp.ravel()/100,f/1000,k,X.ravel()/100]
    def un(x): return (x[:6*n].reshape(n,6),x[6*n:8*n].reshape(n,2)*100,x[8*n]*1000,x[8*n+1:8*n+3]),x[nc:].reshape(-1,3)*100
    def fun(x):
        (c,pp,f,k),X=un(x); r=(proj(c[a],pp[a],f,k,X[j])[0]-uv)/s[:,None]/fs
        q=np.r_[pp.ravel()/SPP,(f-FP)/(SF*FP),k/SK,(c[0]-G[0])/np.r_[[1e-4]*3,[.1]*3],(np.linalg.norm(c[3,3:]-c[0,3:])-np.linalg.norm(G[3,3:]-G[0,3:]))/.1]
        return np.r_[r.ravel(),q*3]
    m=2*len(a); J=lil_matrix((m+2*n+1+2+7,len(x0)),dtype=int); r=np.arange(len(a))
    for z in (0,1):
        for q in range(6): J[2*r+z,6*a+q]=1
        J[2*r+z,6*n+2*a+z]=1; J[2*r+z,8*n]=1; J[2*r+z,8*n+1]=1; J[2*r+z,8*n+2]=1
        for q in range(3): J[2*r+z,nc+3*j+q]=1
    J[m:,:nc]=1
    S=least_squares(fun,x0,jac_sparsity=J,loss=loss,max_nfev=it,x_scale='jac'); cam,X=un(S.x); return cam,X,np.linalg.norm(proj(cam[0][a],cam[1][a],cam[2],cam[3],X[j])[0]-uv,axis=1),a,j
def real(X):
    o=np.maximum(abs(X[:,0]),abs(X[:,2])); return ~((o>193)&(X[:,1]<212))&(o<900)&(X[:,1]>-900)&(X[:,1]<700)
def run(tag,SPP,SK,use=(0,1,2,3),verbose=1):
    b=np.load('ba_clean.npz'); u=list(use); P=[t for t in ([(u.index(o[0]),*o[1:]) for o in t if o[0] in u] for t in json.load(open('tracks.json'))) if len(t)>1]
    ck=[[(u.index(o[0]),*o[1:]) for o in t if o[0] in u] for t in json.load(open('clicks0.json'))]
    cam=(b['c'][u],np.zeros((len(u),2)),2784.,np.zeros(2)); T=P
    for fs,cut in ((10,30),(3,8),(1,4),(1,4)):
        X=triall(cam,T)[0]; T=[t for t,g in zip(T,real(X)) if g]
        cam,X,res,a,j=solve(cam,T+ck,[1]*len(T)+[1.]*len(ck),fs,SPP,SK); w=np.zeros(len(T)+len(ck)); np.maximum.at(w,j,res)
        if verbose: print(tag,len(T),'med',np.median(res).round(2),'f',round(cam[2]),'k',cam[3].round(4),'pp',cam[1].round(0).tolist(),'clicks',w[-3:].round(1),flush=True)
        T=[t for t,q in zip(T,w) if q<cut]
    X=triall(cam,T)[0]; np.savez(f'b5_{tag}.npz',c=cam[0],pp=cam[1],f=cam[2],k=cam[3],X=X); json.dump(T,open(f'b5_{tag}.json','w'))
    XC=triall(cam,ck)[0]; print(tag,'corners Ar,Dt,Cr',XC.round(1).tolist()); return cam,T,X
if __name__=='__main__':
    run('a',25.,0.02); run('b',1.,0.02); run('c',60.,0.05)
