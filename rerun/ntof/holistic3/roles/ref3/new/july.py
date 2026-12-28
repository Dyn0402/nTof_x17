"""July edges (4 photos, cameras of ba6) fitted with the May profile times one scale lam. Same piece -> lam=1 and a residual as good as with free knots."""
import sys; sys.path[:0]=['.','new']
import numpy as np
from scipy.optimize import least_squares
import capfit as F
from ba5 import rays
v=np.load('new/joint.npz'); kn=v['kn']; R=v['x'][6:]; Lc=v['x'][5]; A=F.edges(); RR=np.r_[0,R,1.6]; KK=np.r_[0,kn,Lc]
cyl=(np.array([0,.9,1.9,4.9,8.9,14.9,56.9,62.9,66.9,70.9,74.9,86.9]),np.array([0,2.226,4.7,8.11,10.275,11.5,11.5,10.275,8.106,5.608,4.521,4.4]))
def run(cam,prof,free=True,up=1):
    c,pp,f,k=cam; a=A[:,0].astype(int); d=rays(c[a],pp[a],f,k,A[:,2:4]); o=c[a,3:]
    def geo(x):
        P=np.array([x[0],-35,x[1]]); u=np.array([x[2],1,x[3]]); u/=np.linalg.norm(u); n=np.cross(d,u); L=np.linalg.norm(n,axis=1); w=P-o; D=abs((n*w).sum(1))/L; dd=(d*w).sum(1); uu=w@u; du=d@u; s=(du*dd-uu)/(1-du**2); return D,s,(dd-du*uu)/(1-du**2)
    best=None
    for s0 in (-40,-32,-25):
        def fun(x):
            D,s,t=geo(x); l=x[5] if free else 1; return (D-l*np.interp((s-x[4])/l,*prof))*f/t
        q=least_squares(fun,[-15,-3,0,0,s0,1.],loss='soft_l1',x_scale=[1,1,.02,.02,3,.02]); best=q if best is None or q.cost<best.cost else best
    r=fun(best.x); return best.x,np.sqrt((r**2).mean()),best.cost,geo(best.x)[1]
for tag in ('skip','std'):
    cam=F.load(tag); x,r,y,*_=F.fit(cam,A); print(tag,'free knots: rms',np.sqrt((r**2).mean()).round(2),'height range',y.min().round(),y.max().round())
    for nm,p in (('May profile',(KK,RR)),('drawn wrap',cyl)):
        for fr in (True,False): x,rm,c,s=run(cam,p,fr); print('  ',nm,'scale free' if fr else 'scale 1','lam %.3f nose y %.1f rms %.2f cost %.0f; s covered %.0f-%.0f'%(x[5],-35+x[4],rm,c,(s-x[4]).min(),(s-x[4]).max()))
