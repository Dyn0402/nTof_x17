import json,numpy as np,sys
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Ro
from cam import poses,Cam
N=['081055216','081056955','081059546','081100684','081103294']
P=poses(); 
T=json.load(open('tracks.json')); W,HH=3000,4000
def init(n):
    q=P.get('0722_'+n) or P['0722_081055216']
    C=Cam(q,(W,HH)); return np.r_[Ro.from_matrix(C.R).as_rotvec(),C.c]
cams=np.array([init(n) for n in N]); cams[1]=0.35*cams[0]+0.65*cams[2] if False else cams[2]
FP=2790.; WF=30.; SPR=float(sys.argv[1]) if len(sys.argv)>1 else 0.003; TAG=sys.argv[2] if len(sys.argv)>2 else 'tight'
def proj(c,f,k,X):   # c per obs
    q=np.einsum('nij,nj->ni',Ro.from_rotvec(c[:,:3]).as_matrix(),X-c[:,3:]); x=q[:,:2]/q[:,2:]; r2=(x**2).sum(1)
    return np.array([W/2,HH/2])+(f*(1+k[0]*r2+k[1]*r2**2))[:,None]*x, q[:,2]
def tri(c,f,k,obs):
    c=np.asarray(c)
    A=np.zeros((3,3));b=np.zeros(3)
    for a,u,v in obs:
        x=(np.array([u,v])-[W/2,HH/2])/f[a]; y=x.copy()
        for _ in range(6): r2=(y**2).sum(); y=x/(1+k[0]*r2+k[1]*r2**2)
        d=np.r_[y,1]@Ro.from_rotvec(c[a,:3]).as_matrix(); d/=np.linalg.norm(d); M=np.eye(3)-np.outer(d,d); A+=M;b+=M@c[a,3:]
    return np.linalg.lstsq(A,b,rcond=None)[0]
def solve(c,f,k,T,loss='soft_l1',sf=0.03,it=40,fs=1.0,shared=False):
    X=np.array([tri(c,f,k,o) for o in T])
    a=np.array([o[0] for t in T for o in t]); uv=np.array([o[1:] for t in T for o in t]); j=np.array([i for i,t in enumerate(T) for o in t])
    nc=5*6+5+2; n=nc+3*len(T); x0=np.r_[c.ravel(),f/1000,k,X.ravel()/100]
    c0=c.copy()
    def un(x): return x[:30].reshape(5,6),x[30:35]*1000,x[35:37],x[nc:].reshape(-1,3)*100
    def fun(x):
        c,f,k,X=un(x); r=(proj(c[a],f[a],k,X[j])[0]-uv)/fs
        return np.r_[r.ravel(),WF*(f-FP)/(sf*FP),WF*(f-f.mean())/(SPR*FP),k/0.1,(c[0]-c0[0])/np.r_[[1e-4]*3,[.1]*3],[(np.linalg.norm(c[2,3:]-c[0,3:])-np.linalg.norm(c0[2,3:]-c0[0,3:]))/.1]]
    m=2*len(a); J=lil_matrix((m+10+2+6+1,n),dtype=int); r=np.arange(len(a))
    for s in range(6):
        for z in (0,1): J[2*r+z,6*a+s]=1
    for z in (0,1):
        J[2*r+z,30+a]=1; J[2*r+z,35]=1; J[2*r+z,36]=1
        for s in range(3): J[2*r+z,nc+3*j+s]=1
    J[m:m+10,30:35]=1; J[m+10:m+12,35:37]=1; J[m+12:m+19,0:30]=1
    s=least_squares(fun,x0,jac_sparsity=J,loss=loss,max_nfev=it,x_scale='jac',method='trf')
    c,f,k,X=un(s.x); res=np.linalg.norm(proj(c[a],f[a],k,X[j])[0]-uv,axis=1); return c,f,k,X,res,a,j,s
def pnp(c,f,k,i,others):
    import cv2
    A=[];B=[]
    for t in T:
        o=[x for x in t if x[0] in others]; m=[x for x in t if x[0]==i]
        if len(o)>=2 and m: A.append(tri(c,f,k,o)); B.append(m[0][1:])
    A=np.array(A);B=np.array(B); K=np.array([[f[i],0,W/2],[0,f[i],HH/2],[0,0,1.]])
    ok,rv,tv,inl=cv2.solvePnPRansac(A,B,K,np.r_[k,0,0],iterationsCount=20000,reprojectionError=12.); R=cv2.Rodrigues(rv)[0]
    print('pnp',i,len(A),len(inl)); return np.r_[Ro.from_matrix(R).as_rotvec(),(-R.T@tv).ravel()]
if __name__=='__main__':
    f=np.full(5,FP);k=np.array([-0.0233,0.]); c=cams
    c[1]=pnp(c,f,k,1,(0,2,3)); print(c.round(3))
    # first pass: only tracks, robust; then prune
    TT=T
    for fsc,cut in ((5,8),(1,3)):
        c,f,k,X,res,a,j,s=solve(c,f,k,TT,fs=fsc)
        w=np.zeros(len(TT)); np.maximum.at(w,j,res); z=proj(c[a],f[a],k,X[j])[1]; bad=np.zeros(len(TT),bool); bad[j[z<0]]=1
        print(len(TT),'med',np.median(res).round(2),'f',f.round(0),'k',k.round(4),'keep',((w<cut)&~bad).sum(),flush=True)
        TT=[t for t,q,b in zip(TT,w,bad) if q<cut and not b]
    c,f,k,X,res,a,j,s=solve(c,f,k,TT,loss='linear'); print('final',len(TT),res.mean(),np.sqrt((res**2).mean()),f,k); print(c.round(3))
    print([int((a==i).sum()) for i in range(5)])
    np.savez(f'ba_{TAG}.npz',c=c,f=f,k=k,X=X,n=np.array([len(t) for t in TT])); json.dump(TT,open('tracks_ok.json','w'))
