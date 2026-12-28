"""Capsule as a body of revolution: every silhouette ray touches it, so distance(ray, axis) = R(s). Axis (4 parameters) and R at knots fitted to snapped edges in 4 photos."""
import cv2,glob,numpy as np,json,sys
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter,map_coordinates
from ba5 import *
N=['081055216','081056955','081059546','081100684']
E={0:((960,2625),[(133,300),(163,410),(205,530),(230,640),(242,740),(262,850)],[(835,300),(838,410),(860,530),(895,620),(910,700),(900,800),(870,890)]),
1:((1144,2632),[(50,170),(65,260),(100,360),(130,450),(143,560),(142,640),(170,735)],[(705,130),(712,250),(730,360),(755,450),(775,540),(778,610),(760,710)]),
2:((1025,2675),[(238,650),(237,740),(250,810)],[(750,230),(755,290),(748,400),(752,480),(765,560),(785,650),(785,730),(765,800)]),
3:((1435,2400),[(200,320),(192,420),(190,500),(180,590),(180,640),(195,740)],[(690,300),(697,380),(697,470),(680,570),(685,650),(672,740)])}
def snap(i,side,sig=1.0,win=3.5):
    im=cv2.imread(glob.glob(f'../photos/2026-12-26_zip/*20260722_{N[i]}*')[0]).astype(float); (x0,y0),L,Rr=E[i]; p=np.array(L if side==0 else Rr,float)/6+[x0,y0]
    ox,oy=int(p[:,0].min())-60,int(p[:,1].min())-60; im=im[oy:oy+400,ox:ox+400]; G=[gaussian_filter(im[...,q],sig) for q in range(3)]; out=[]
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; t=np.arange(0,d[-1],3.); P=np.c_[np.interp(t,d,p[:,0]),np.interp(t,d,p[:,1])]
    T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; nn=np.c_[-T[:,1],T[:,0]]; w=np.arange(-win,win+.01,.1)
    for q,n in zip(P,nn):
        s=q+w[:,None]*n; v=np.array([map_coordinates(g,[s[:,1]-oy,s[:,0]-ox],order=3) for g in G]); g=np.sqrt((np.gradient(v,.1,axis=1)**2).sum(0)); k=g.argmax(); out.append((*s[k],g[k],w[k]))
    return np.array(out)
def load(tag):
    b=np.load(f'b6_{tag}.npz'); return b['c'],b['pp'],float(b['f']),b['k']
def edges(sig=1.0):
    A=[]
    for i in E:
        for z in (0,1):
            o=snap(i,z,sig); o=o[(abs(o[:,3])<3.3)&(o[:,2]>4)]; A+=[(i,z,x,y,w) for x,y,g,w in o]
    return np.array(A)
def fit(cam,A,use=(0,1,2,3),kn=(-52,-42,-32,-22),shift=0.):
    c,pp,f,k=cam; A=A[np.isin(A[:,0],use)]; a=A[:,0].astype(int); d=rays(c[a],pp[a],f,k,A[:,2:4]); o=c[a,3:]; kn=np.array(kn,float)
    def geo(x):
        P=np.array([x[0],-35,x[1]]); u=np.array([x[2],1,x[3]]); u/=np.linalg.norm(u); n=np.cross(d,u); L=np.linalg.norm(n,axis=1); w=P-o; D=abs((n*w).sum(1))/L
        # closest point on the axis
        dd=(d*w).sum(1); uu=w@u; du=d@u; s=(du*dd-uu)/(1-du**2); t=(dd-du*uu)/(1-du**2); return D,P[1]+s*u[1],t
    def fun(x): D,y,t=geo(x); return np.r_[(D-np.interp(y,kn,x[4:]))*f/t, (np.diff(x[4:],2)/3 if len(kn)>2 else [])]
    s=least_squares(fun,np.r_[-15,-3,0,0,[12.5]*len(kn)],loss='soft_l1',x_scale=np.r_[1,1,.02,.02,[1]*len(kn)]); D,y,t=geo(s.x); r=fun(s.x)[:len(A)]
    return s.x,r,y,t,D,a
if __name__=='__main__':
    A=edges(); print('edge points',len(A),'mean snap',[round(A[(A[:,0]==i)&(A[:,1]==z),4].mean(),2) for i in range(4) for z in (0,1)])
    for tag in ('skip','std','nopp'):
        cam=load(tag)
        for use in ((0,1,2,3),(0,1),(0,3),(1,3),(1,2)):
            x,r,y,t,D,a=fit(cam,A,use); print(tag,use,'axis at y=-35',x[:2].round(1),'slope',x[2:4].round(3),'OD at y',dict(zip((-52,-42,-32,-22),(2*x[4:]).round(2).tolist())),'rms px',np.sqrt((r**2).mean()).round(2),'depth',[round(t[a==i].mean()) for i in use],'y',y.min().round(),y.max().round())
