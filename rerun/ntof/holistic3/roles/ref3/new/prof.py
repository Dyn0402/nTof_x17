"""Capsule as body of revolution seen by two posed cameras: distance(edge ray, axis)=R(s). s from the nose tip upwards."""
import numpy as np,cv2,sys
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter,map_coordinates
import pose
K={'A':'0515_155315127','B':'0515_155317332'}
Y=lambda a,xs: [(x,a+20*i) for i,x in enumerate(xs) if x is not None]
E={'A':(Y(1540,[1510.3,1502.5,1501.5,1500.6,1500,1497,1493,1487,1478,1471,1469.5,1469,1470,1472,1474,1475,1476,1476,1476,1476.5,1477,1473,1472,1474.5,1481.5,1488.5,1504,1521]),
        Y(1540,[1558,1564.5,1570.5,1574,1577,1580,1584.5,1590.5,1602.5,1609,1611,1612,1612.5,1612.5,1612.5,1612,1611,1610,None,None,None,None,1613,1613,1610,1601,1585,1573]),(1538,1529.4),(1548,2099.7)),
   'B':(Y(1700,[1924,1921,1920,1918,1915.6,1903,1893,1888,1887.5,1887.5,1887.5,1888,1888.4,1887.5,1886.6,1884,1883,1884.4,1889.7,1899,1918]),
        Y(1700,[1966,1970,1972.5,1975,1978.8,None,1996,1997,1997,1996.6,1995.6,1995.3,1995.3,1995.3,1996,1996.5,1996.5,1995.3,1986.6,1975.6,1961.6]),(1948,1679),(1939.7,2118))}
def edges(n,win=3.5,sig=1.):
    im=cv2.imread(K[n]+'.jpg').astype(float); out=[]
    for z in (0,1):
        p=np.array(E[n][z],float); ox,oy=(p.min(0)-40).astype(int); c=im[oy:int(p[:,1].max())+40,ox:int(p[:,0].max())+40]; G=[gaussian_filter(c[...,q],sig) for q in range(3)]
        for i in range(len(p)-1):
            if p[i+1,1]-p[i,1]>25: continue
            for t in np.arange(0,1,.2):
                q=p[i]*(1-t)+p[i+1]*t; T=p[i+1]-p[i]; T/=np.linalg.norm(T); m=np.array([-T[1],T[0]])*(1 if z==0 else -1)  # m points outwards
                w=np.arange(-win,win+.01,.1); s=q+w[:,None]*m; v=np.array([map_coordinates(g,[s[:,1]-oy,s[:,0]-ox],order=1) for g in G]); g=np.sqrt((np.gradient(v,.1,axis=1)**2).sum(0)); k=g.argmax()
                if g[k]>3 and abs(w[k])<win-.15: out.append((z,*s[k],*q,w[k]))
    return np.array(out)
def fit(P,f,Ed,kn,use='AB',k=0,axis=None,smooth=1.):
    d=[];o=[];L=[];S=[]
    for i,n in enumerate(use):
        e=Ed[n]; d.append(pose.ray(P[n],f,e[:,1:3],k)); o.append(np.repeat(P[n][None,3:6],len(e),0)); L+=[i]*len(e); S+=list(e[:,0])
    d=np.vstack(d);o=np.vstack(o);L=np.array(L);S=np.array(S); tips=[(P[n][3:6],pose.ray(P[n],f,[E[n][2],E[n][3]],k)) for n in use]
    def ax(x): u=np.array([x[2],-1,x[3]]); u/=np.linalg.norm(u); return np.array([x[0],x[4],x[1]]),u   # x[4]=y of nose tip
    def sD(p,u,o,d):
        n=np.cross(d,u); n/=np.linalg.norm(n,axis=1)[:,None]; w=p-o; D=(n*w).sum(1); dd=(d*w).sum(1); uu=w@u; du=d@u; s=(du*dd-uu)/(1-du**2); return D,s,(dd-du*uu)/(1-du**2)
    def fun(x):
        p,u=ax(x); D,s,t=sD(p,u,o,d); r=(abs(D)-np.interp(s,kn,x[6:]))*f/t; q=[]
        for c,R in tips:
            _,s1,t1=sD(p,u,np.repeat(c[None],2,0),R); q+=[(s1[1]-0)*f/t1[1]/2,(s1[0]-x[5])*f/t1[0]/2]
        return np.r_[r,np.array(q),smooth*np.diff(x[6:],2)/2]
    x0=np.r_[224.5,-228,0,0,236,97,np.interp(kn,[0,15,62,75,97],[4,12,12,7,4])] if axis is None else axis
    s=least_squares(fun,x0,loss='soft_l1',x_scale=np.r_[5,20,.05,.05,5,5,[1]*len(kn)]); p,u=ax(s.x); D,ss,t=sD(p,u,o,d); r=fun(s.x)[:len(D)]
    return s.x,r,ss,D,t,L,S,u
if __name__=='__main__':
    P,f,_,_=pose.solve(); Ed={n:edges(n) for n in 'AB'}; kn=np.r_[1.5,np.arange(5,96,5.)]
    for n in 'AB': print(n,len(Ed[n]),'snap L/R',[round(Ed[n][Ed[n][:,0]==z,5].mean(),2) for z in (0,1)])
    for lab,(PP,ff,kk) in {'base':(P,f,0),'f3080':(*pose.solve(3080)[:2],0),'f3210':(*pose.solve(3210)[:2],0),'k+':(*pose.solve(None,.02)[:2],.02),'k-':(*pose.solve(None,-.02)[:2],-.02)}.items():
        x,r,s,D,t,L,S,u=fit(PP,ff,Ed,kn,k=kk); print(lab,'nose',x[[0,4,1]].round(1),'tilt',x[2:4].round(3),'len',x[5].round(1),'rms',np.sqrt((r**2).mean()).round(2),'t',t[L==0].mean().round(),t[L==1].mean().round()); print('   OD',dict(zip(kn.astype(int).tolist(),(2*x[6:]).round(1).tolist())))
        # each photo's own diameter: left+right halves
        if lab=='base':
            for i in (0,1): print('   tip clicks, side means r by photo',i,[(round(r[(L==i)&(S==z)].mean(),2),round(r[(L==i)&(S==z)].std(),2)) for z in (0,1)])
            for i in (0,1):
                a=[np.interp(kn,s[(L==i)&(S==z)][np.argsort(s[(L==i)&(S==z)])],abs(D[(L==i)&(S==z)])[np.argsort(s[(L==i)&(S==z)])]) for z in (0,1)]; print('   photo','AB'[i],'L+R',(a[0]+a[1]).round(1).tolist(),'L-R',(a[0]-a[1]).round(1).tolist())
            np.savez('prof_base.npz',x=x,kn=kn,s=s,D=D,L=L,S=S,u=u)
