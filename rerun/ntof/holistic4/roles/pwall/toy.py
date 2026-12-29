"""toy.py -- straight muons (cos^2) through both opposite plastics: share that crosses the read-out part of the probe wall (survey geometry: plastics 2 x 200 mm at u -218..-18 and -14.6..185, |y|<150, w 412-432; wall u -225..175, |y|<250, w 330-333)"""
import numpy as np
r=np.random.default_rng(1); n=4000000
# points on the two plastic mid-planes, weight = flux x solid angle : dN ~ cos^2(th) * |cosn1 cosn2| / d^2
def pl(k): b=r.integers(0,2,k); return np.where(b==0,r.uniform(-218,-18,k),r.uniform(-14.6,185.4,k)),r.uniform(-150,150,k)
uX,yX=pl(n); uY,yY=pl(n); W=422.; xX,xY=uX,-uY   # opposite arms are mirrored in u
d=np.stack([xY-xX,yY-yX,np.full(n,2*W)],1); L=np.linalg.norm(d,axis=1); cz=abs(d[:,1])/L; w=cz**2*(2*W/L)**2/L**2
for nm,P,f in(('probe',331.5,1),('tag',-331.5,-1)):
    t=(P+W)/(2*W); x=xX+t*d[:,0]; y=yX+t*d[:,1]; u=-x if f==1 else x; ok=(u>-225)&(u<175)&(abs(y)<250); print(nm,'crosses the read-out wall',(w*ok).sum()/w.sum())
    if f==1:
        for lo,hi in((-225,-125),(-125,-25),(-25,75),(75,175)): print('  group',lo,hi,(w*((u>lo)&(u<hi))).sum()/w.sum())
print('median |angle| to horizontal',np.degrees(np.arcsin(np.median(cz))))
