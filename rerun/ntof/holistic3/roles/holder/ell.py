"""ell.py: sub-pixel radial edges of the B4C disc and of the plate opening in the July photos -> ellipse fits (ell.json)"""
import json,glob,numpy as np
from PIL import Image,ImageOps
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.optimize import least_squares
B='/media/ucla/work/ntof_pass2/holistic3/photos/2026-12-26_zip/PXL_20260714_'
S={'180727866':((850+990/1.9,1600+873/1.9),298/1.9),'180726382':((700+955/1.9,1700+815/1.9),296/1.9),'180724002':((750+908/1.9,1950+770/1.9),298/1.9),'180729209':((850+1030/1.9,1550+797/1.9),296/1.9)}
def fitell(p):
    # centre, a, b, th ; geometric-ish distance
    def f(q):
        c,s=np.cos(q[4]),np.sin(q[4]); d=p-q[:2]; u=(d[:,0]*c+d[:,1]*s)/q[2]; v=(-d[:,0]*s+d[:,1]*c)/q[3]; r=np.hypot(u,v); return (r-1)*np.hypot(*d.T)/r
    o=least_squares(f,[*p.mean(0),np.ptp(p[:,0])/2,np.ptp(p[:,1])/2+.5,.3],loss='soft_l1',f_scale=.7); return o.x,f(o.x)
out={}
for k,((cx,cy),r0) in S.items():
    a=np.asarray(ImageOps.exif_transpose(Image.open(glob.glob(B+k+'*')[0])),float)
    sat=a[...,0]-a[...,2]; sat=gaussian_filter(sat,.8); lum=gaussian_filter(a.sum(2)/3,.8); res={}
    for nm,lo,hi,sgn in(('disc',.93,1.05,1),('open',1.01,1.12,-1)):
        P=[]
        for t in np.radians(np.arange(0,360,1.5)):
            r=np.arange(lo*r0,hi*r0,.25); x,y=cx+r*np.cos(t),cy+r*np.sin(t); g=sgn*np.gradient(map_coordinates(sat,[y,x],order=1))
            i=np.argmax(g); 
            if g[i]>1.2 and 0<i<len(g)-1: P.append((x[i],y[i]))
        P=np.array(P); q,rs=fitell(P); m=abs(rs)<2.5; q,rs=fitell(P[m]); res[nm]=dict(q=q.tolist(),n=int(m.sum()),of=len(P),rms=float(rs.std()))
        print(k,nm,q.round(2),m.sum(),len(P),rs.std().round(2))
    out[k]=res
json.dump(out,open('ell.json','w'))
