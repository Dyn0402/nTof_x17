"""Outline of the 3He capsule in 0810_071953439 (seen from below) against bodies of revolution. Free: position (2), in-plane angle, size, inclination. Distance = f/size, f=2446 px (21 mm equivalent)."""
import numpy as np,cv2,sys
from scipy.optimize import minimize
sys.path.insert(0,'new')
P=np.array([(1378,1799.5),(1388,1800),(1396,1805),(1403,1816),(1400,1830),(1397,1845),(1396,1860),(1393,1875),(1385,1890),(1370,1904),(1355,1915),(1340,1930),(1325,1943),(1355,1801.5),(1340,1802),(1325,1806),(1310,1815),(1295,1829),(1280,1841),(1260,1852),(1245,1864),(1238,1876),(1232,1895),(1231,1910),(1234,1928),(1245,1942)],float)
P=np.vstack([P,np.array([tuple(map(float,q.split(','))) for q in open('new2/aug_bottom.txt').read().split()])])
f=2446.;PP=np.array([2016,1512.])
def body(name):
    v=np.load('new/joint.npz'); z=np.r_[0,v['kn'],v['x'][5]]; R=np.r_[0,v['x'][6:],1.6]
    if name=='May': return z,R
    if name=='drawn':
        c=[(0,0),(.9,2.226),(1.9,4.7),(4.9,8.11),(8.9,10.275),(14.9,11.5),(56.9,11.5),(62.9,10.275),(66.9,8.106),(70.9,5.608),(74.9,4.521),(86.9,4.4)]; return np.array(c).T
    if name=='round nose':   # May, but the last 20 mm replaced by a rounder end
        z=np.arange(0,97.5,.5); r=np.interp(z,np.r_[0,v['kn'],v['x'][5]],R); e=12.3*np.sqrt(np.clip(1-((14-z)/14)**2,0,1)); r[z<14]=e[z<14]; return z,r
    if name=='sphere-ended short': z,r=body('round nose'); return z*.9,r
def outline(p,b,S=4):
    x0,y0,phi,s,th=p; z,R=b; zz=np.arange(0,z[-1],1.); r=np.interp(zz,z,R); d=f/s; a=np.linspace(0,2*np.pi,48,endpoint=False)
    u=np.array([np.cos(phi)*np.cos(th),np.sin(phi)*np.cos(th),np.sin(th)]); e1=np.array([-np.sin(phi),np.cos(phi),0]); e2=np.cross(u,e1)   # nose (z=0) towards camera when th>0
    c=np.array([(x0-PP[0])/f,(y0-PP[1])/f,1.])*d; Q=c+(zz-z[-1]/2)[:,None,None]*u+r[:,None,None]*(np.cos(a)[:,None]*e1+np.sin(a)[:,None]*e2); q=Q[...,:2]/Q[...,2:]*f+PP
    m=np.zeros((200*S,220*S),np.uint8); o=np.array([1210,1775])
    for i in range(len(zz)-1): cv2.fillConvexPoly(m,cv2.convexHull(np.round((np.vstack([q[i],q[i+1]])-o)*S).astype(np.int32)),1)
    return m,o,S
def cost(p,b,full=False):
    m,o,S=outline(p,b); D=cv2.distanceTransform(m,2,5)-cv2.distanceTransform(1-m,2,5); q=(P-o)*S; q=np.clip(q,0,[m.shape[1]-1,m.shape[0]-1]).astype(int); r=D[q[:,1],q[:,0]]/S
    return r if full else (np.minimum(abs(r),6)**2).sum()
if __name__=='__main__':
    ov=[]
    for n in ('May','round nose','sphere-ended short','drawn'):
        b=body(n); best=None
        for th in (.4,.7,1.,1.2):
            for s in (3.6,4.3):
                q=minimize(cost,[1318,1878,np.arctan2(-95,110),s,th],args=(b,),method='Nelder-Mead',options=dict(initial_simplex=np.array([1318,1878,-.71,s,th])+np.vstack([np.zeros(5),np.diag([8,8,.1,.3,.15])]),maxiter=600))
                if best is None or q.fun<best.fun: best=q
        r=cost(best.x,b,True); print(n,'rms %.2f px'%np.sqrt((r**2).mean()),'px/mm %.2f inclination %.0f deg distance %.0f mm'%(best.x[3],np.degrees(best.x[4]),f/best.x[3]),'max',abs(r).max().round(1))
        m,o,S=outline(best.x,b); import glob; im=cv2.imread(glob.glob('../photos/2026-12-26_zip/*0810_071953*')[0])[1775:1975,1210:1430]; im=cv2.resize(im,None,fx=4,fy=4); cv2.drawContours(im,cv2.findContours(m,0,1)[0],-1,(0,0,255),1); [cv2.circle(im,tuple(((p-o)*4).astype(int)),3,(0,255,0),-1) for p in P]; ov.append(im)
    cv2.imwrite('new2/augfit.png',np.hstack(ov))
