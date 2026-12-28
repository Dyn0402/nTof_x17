"""Pose of 0515_155315 (A) and 0515_155317 (B) from the screws of one 440 mm gas frame. Pattern from 0301 (hom.py): pitch 55 mm, 6 mm inset. Frame: x right, y down, z away from camera; window plane z=0."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
q={0:6,1:55,2:110,3:165,4:220,5:275,6:330,7:385,8:434}
def sc(side,n): u=q[n]; return {'t':(u,6),'b':(u,434),'l':(6,u),'r':(434,u)}[side]
CL={'A':{('t',0):(447,970),('t',1):(667,970),('t',2):(911,975),('t',3):(1149,980),('t',4):(1382,983),('t',5):(1614,987),('t',6):(1842,986),('t',7):(2063,991),('l',3):(490,1668),('l',4):(500,1905),('l',5):(515,2132),('l',6):(530,2358),
 ('r',1):(2129,1212),('r',2):(2122.5,1438),('r',3):(2116,1661),('r',4):(2112,1877),('r',5):(2111,2090),('r',6):(2109,2300),('b',2):(977,2746),('b',3):(1199,2729),('b',4):(1417,2718),('b',5):(1628,2709)},
'B':{('t',0):(1497,1227),('t',1):(1639,1221),('t',2):(1812,1215),('t',3):(1990,1207),('t',4):(2179,1200),('t',5):(2376,1191),('t',6):(2579,1183),('l',2):(1493,1567),('l',3):(1493,1740),('l',4):(1488,1914),('l',5):(1485,2083),('l',6):(1483,2252),
 ('b',2):(1777,2606),('b',3):(1943,2621),('b',4):(2121,2649),('b',5):(2306,2680)}}
for _n in list(CL['A']):
    if _n[0]=='r': del CL['A'][_n]   # these screws belong to the neighbour frame
WH=(3024,4032)
def pr(p,f,X,k=0):
    Y=Ro.from_rotvec(p[:3]).apply(np.atleast_2d(X)-p[3:6]); a=Y[:,:2]/Y[:,2:]; return np.array(WH)/2+f*a*(1+k*(a**2).sum(1))[:,None]
def ray(p,f,uv,k=0):
    a=(np.atleast_2d(uv)-np.array(WH)/2)/f; b=a.copy()
    for _ in range(6): b=a/(1+k*(b**2).sum(1))[:,None]
    d=Ro.from_rotvec(p[:3]).inv().apply(np.c_[b,np.ones(len(b))]); return d/np.linalg.norm(d,axis=1)[:,None]
def pts(n): return np.array([(*sc(*k),0) for k in CL[n]],float),np.array(list(CL[n].values()),float)
def solve(f0=None,k=0,sp=.012,drop=()):
    D={n:pts(n) for n in 'AB'}
    def un(x): return {'A':x[:6],'B':x[6:12]},x[12]*1000
    def fun(x):
        P,f=un(x); f=f0 or f; return np.r_[tuple((pr(P[n],f,D[n][0],k)-D[n][1]).ravel() for n in 'AB')+(( x[12]-3.145)/(3.145*sp),)]
    s=least_squares(fun,np.r_[0,0,0,220,220,-650, 0,.3,0,0,220,-800,3.145],loss='soft_l1',x_scale=np.r_[[.02]*3,[10]*3,[.02]*3,[10]*3,.02]); P,f=un(s.x); f=f0 or f
    return P,f,{n:pr(P[n],f,D[n][0],k)-D[n][1] for n in 'AB'},s.cost
if __name__=='__main__':
    for f0 in (None,3080,3145,3210):
        for k in (0,.02,-.02):
            P,f,R,c=solve(f0,k); print(f0,k,'f',round(f),'cost',round(c,1),{n:(P[n][3:].round(1).tolist(),np.sqrt((R[n]**2).mean()).round(2)) for n in 'AB'})
    P,f,R,c=solve()
    for n in 'AB': print(n,{a+str(b):r.round(1).tolist() for (a,b),r in zip(CL[n],R[n])})
