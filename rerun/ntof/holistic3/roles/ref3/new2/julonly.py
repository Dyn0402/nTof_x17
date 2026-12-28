"""3He capsule, July photos only."""
import sys; sys.path[:0]=['.','new']
import numpy as np, capfit as F
from ba5 import rays
from scipy.optimize import least_squares
v=np.load('new/joint.npz'); KK=np.r_[0,v['kn'],v['x'][5]]; RR=np.r_[0,v['x'][6:],1.6]
NK=[(0,1002,2599),(0,1057,2599),(1,1171,2607),(1,1224,2607),(2,1075.6,2673),(2,1120,2673),(2,1079,2662),(2,1117,2662),(3,1489,2417),(3,1530,2417)]
A=F.edges(); out=[]
for tag in ('skip','std','nopp'):
    cam=F.load(tag); kn=np.arange(-72,-6,6.); x,r,y,t,D,a=F.fit(cam,A,kn=kn); OD=2*x[4:]; print(tag,'rms %.2f'%np.sqrt((r**2).mean()),dict(zip(kn.astype(int).tolist(),OD.round(1).tolist())))
    g=np.arange(-72,-11.9,.5); o=np.interp(g,kn,OD); out.append(o); print('   mean -62..-20: %.2f  volume -72..-12: %.1f cm3'%(o[(g>-62)&(g<-20)].mean(),np.pi/4*(o**2).sum()*.5/1e3))
    c,pp,f,k=cam; n=np.array(NK); ai=n[:,0].astype(int); d=rays(c[ai],pp[ai],f,k,n[:,1:]); P=np.array([x[0],-35,x[1]]); u=np.array([x[2],1,x[3]]); u/=np.linalg.norm(u)
    for i in range(0,len(n),2):
        q=[]
        for j in (i,i+1): m=np.cross(d[j],u); m/=np.linalg.norm(m); w=P-c[ai[j],3:]; dd=d[j]@w; uu=w@u; du=d[j]@u; q.append((abs(m@w),-35+(du*dd-uu)/(1-du**2)*u[1]))
        print('   neck photo',ai[i],'OD %.1f at y %.0f %.0f'%(q[0][0]+q[1][0],q[0][1],q[1][1]),end=';')
    print()
    # May shape with separate radial and axial scale
    aa=A[:,0].astype(int); dr=rays(c[aa],pp[aa],f,k,A[:,2:4]); oo=c[aa,3:]
    def geo(z):
        P=np.array([z[0],-35,z[1]]); u=np.array([z[2],1,z[3]]); u/=np.linalg.norm(u); n=np.cross(dr,u); L=np.linalg.norm(n,axis=1); w=P-oo; D=abs((n*w).sum(1))/L; dd=(dr*w).sum(1); uu=w@u; du=dr@u; return D,(du*dd-uu)/(1-du**2),(dd-du*uu)/(1-du**2)
    for lz in (.8,.9,1.,1.05,1.1,1.2,1.3):
        fun=lambda z:(lambda D,s,t:(D-z[5]*np.interp((s-z[4])/lz,KK,RR))*f/t)(*geo(z)); b=min((least_squares(fun,[-15,-3,0,0,s0,1.],loss='soft_l1',x_scale=[1,1,.02,.02,3,.02]) for s0 in (-48,-40,-32)),key=lambda q:q.cost); print('   axial %.2f radial %.3f cost %.0f'%(lz,b.x[5],b.cost),end=';')
    print()
