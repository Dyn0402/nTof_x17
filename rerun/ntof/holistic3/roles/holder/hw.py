"""hw.py: strip width, washer and disc in px in the four July photos -> disc diameter for 20 mm bar, 20 mm washer"""
import json,numpy as np
from ell import *  # reruns the ellipse fits
from pose import N,W,xy
E=json.load(open('ell.json')); R=[]
for k in S:
    a=np.asarray(ImageOps.exif_transpose(Image.open(glob.glob(B+k+'*')[0])),float); 
    ch=[gaussian_filter(a[...,i],.7) for i in range(3)]
    n,w=xy(k,N[k]),xy(k,W[k]); u=(w-n)/np.hypot(*(w-n)); v=np.array([-u[1],u[0]]); r=np.arange(-80,80,.2); LR=[]
    for t in np.r_[np.arange(.42,.62,.01)]:
        p=n+t*(w-n)+r[:,None]*v; pr=np.array([map_coordinates(c,[p[:,1],p[:,0]],order=1) for c in ch]); g=np.abs(np.gradient(pr,axis=1)).sum(0)
        m1=(r>-70)&(r<-30); m2=(r>30)&(r<70); LR.append((r[m1][g[m1].argmax()],r[m2][g[m2].argmax()],t*np.hypot(*(w-n))))
    LR=np.array(LR); wd=LR[:,1]-LR[:,0]; med=np.median(wd); ok=abs(wd-med)<4; sl=np.polyfit(LR[ok,2],(LR[ok,0]+LR[ok,1])/2,1)[0]; wd=np.median(wd[ok])*np.cos(np.arctan(sl))
    P=[]
    for t in np.radians(np.arange(0,360,3)):
        q=np.arange(38,64,.2); x,y=w[0]+q*np.cos(t),w[1]+q*np.sin(t); pr=np.array([map_coordinates(c,[y,x],order=1) for c in ch]); g=np.abs(np.gradient(pr,axis=1)).sum(0); i=g.argmax(); P.append((x[i],y[i]))
    P=np.array(P); q,rs=fitell(P); m=abs(rs)<2; q,rs=fitell(P[m])
    d=2*np.sqrt(np.prod(E[k]['disc']['q'][2:4])); o=2*np.sqrt(np.prod(E[k]['open']['q'][2:4])); wa=2*np.sqrt(q[2]*q[3])
    print(k,'strip %.1f px (n %d, spread %.1f) washer %.1f (%d) disc %.1f open %.1f | D: strip20 %.1f washer20 %.1f open %.1f'%(wd,ok.sum(),(LR[ok,1]-LR[ok,0]).std(),wa,m.sum(),d,o,d/wd*20,d/wa*20,o/wd*20)); R.append((d/wd*20,d/wa*20,o/wd*20))
print(np.mean(R,0),np.std(R,0,ddof=1))
