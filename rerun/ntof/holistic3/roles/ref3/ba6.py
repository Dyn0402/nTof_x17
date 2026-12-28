"""Final BA: SIFT tracks (mirror images dropped) + known corners of the aluminium frames; the frames fix scale and gauge. Variants of priors."""
from ba5 import *
from frame import KN
FPX=json.load(open('frame_px.json'))
def solve6(cam,T,fs,SPP,SK,SF,sF=3.,it=40,skip=(),rs=False,cx=np.zeros((4,3))):
    c,pp,f,k=cam; n=4; X,a,uv,j=triall(cam,T); nc=8*n+3+3*n
    A=[(int(i),KN[q],p) for i,d in FPX.items() for q,p in d.items() if (int(i),q) not in skip]; fa=np.array([q[0] for q in A]); fX=np.array([q[1] for q in A],float); fu=np.array([q[2] for q in A])
    x0=np.r_[c.ravel(),pp.ravel()/100,f/1000,k,cx.ravel()*0,X.ravel()/100]
    # rolling shutter: rotation rate w (rad per image height) applied by row
    def pr(cc,ppp,f,k,w,X,row):
        if not rs: return proj(cc,ppp,f,k,X)[0]
        cc=cc.copy(); R=Ro.from_rotvec(w*((row/HH-.5)[:,None]))*Ro.from_rotvec(cc[:,:3]); cc[:,:3]=R.as_rotvec(); return proj(cc,ppp,f,k,X)[0]
    def un(x): return (x[:24].reshape(4,6),x[24:32].reshape(4,2)*100,x[32]*1000,x[33:35]),x[35:47].reshape(4,3)/100,x[nc:].reshape(-1,3)*100
    def fun(x):
        (c,pp,f,k),w,X=un(x); r=(pr(c[a],pp[a],f,k,w[a],X[j],uv[:,1])-uv)/fs; q=(pr(c[fa],pp[fa],f,k,w[fa],fX,fu[:,1])-fu)/sF*2
        return np.r_[r.ravel(),q.ravel(),3*np.r_[pp.ravel()/SPP,(f-FP)/(SF*FP),k/SK,w.ravel()/.01]]
    m=2*len(a); M=m+2*len(fa)+8+1+2+12; J=lil_matrix((M,len(x0)),dtype=int); r=np.arange(len(a))
    for z in (0,1):
        for q in range(6): J[2*r+z,6*a+q]=1
        for q in range(3): J[2*r+z,35+3*a+q]=1; J[2*r+z,nc+3*j+q]=1
        J[2*r+z,24+2*a+z]=1; J[2*r+z,32]=1; J[2*r+z,33]=1; J[2*r+z,34]=1
    J[m:,:nc]=1
    S=least_squares(fun,x0,jac_sparsity=J,loss='soft_l1',max_nfev=it,x_scale='jac'); cam,w,X=un(S.x)
    res=np.linalg.norm(pr(cam[0][a],cam[1][a],cam[2],cam[3],w[a],X[j],uv[:,1])-uv,axis=1); fr=pr(cam[0][fa],cam[1][fa],cam[2],cam[3],w[fa],fX,fu[:,1])-fu
    return cam,w,X,res,j,[(q[0],[k for k,v in KN.items() if v==q[1]][0],*z.round(1)) for q,z in zip(A,fr)],S.cost
def go(tag,SPP=30.,SK=.02,SF=.01,skip=(),rs=False):
    b=np.load('b5_a.npz'); T=json.load(open('b5_a.json')); cam=(b['c'],b['pp']*0,float(b['f']),b['k']*0)
    for fs,cut in ((10,30),(2,5),(1,4)):
        X=triall(cam,T)[0]; T=[t for t,g in zip(T,real(X)) if g]
        cam,w,X,res,j,fr,cost=solve6(cam,T,fs,SPP,SK,SF,skip=skip,rs=rs); ww=np.zeros(len(T)); np.maximum.at(ww,j,res); T=[t for t,q in zip(T,ww) if q<cut]
    print(tag,len(T),'med',np.median(res).round(2),'f',round(cam[2]),'k',cam[3].round(3),'pp',cam[1].round(0).tolist(),'frame rms',np.sqrt(np.mean([q[2]**2+q[3]**2 for q in fr])/2).round(2),'cost',round(cost)); print('   ',[q for q in fr if abs(q[2])+abs(q[3])>9]); print('    cam',cam[0][:,3:].round(1).tolist(),flush=True)
    np.savez(f'b6_{tag}.npz',c=cam[0],pp=cam[1],f=cam[2],k=cam[3],w=w,rs=rs); return cam
if __name__=='__main__':
    go('std'); go('rs',rs=True); go('nopp',SPP=2.); go('nopp_rs',SPP=2.,rs=True); go('skip',skip=((0,'Ar'),(1,'Ar')))
