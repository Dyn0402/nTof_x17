"""capwidth.py -- outside diameter of the capsule barrel and neck from photo 0722_081100684: edge positions (half height) x scale of the camera pose, with bootstrap of the pose. -> capwidth.csv"""
import numpy as np,pandas as pd; from scipy.optimize import least_squares; from scipy.spatial.transform import Rotation as Ro; from scipy.ndimage import map_coordinates
from PIL import Image,ImageOps; import pose as Q
im=np.asarray(ImageOps.exif_transpose(Image.open('ph/2026-12-26_zip/PXL_20260722_081100684.jpg')).convert('RGB')).astype(float).sum(-1)
c=np.array([1508.,2475.]); ang=np.radians(2.); ax=np.array([np.sin(ang),-np.cos(ang)]); pe=np.array([np.cos(ang),np.sin(ang)]); s=np.arange(-90,90,.25)
def prof(t0,h=3): t=np.arange(t0-h,t0+h+.1,.5); T,S=np.meshgrid(t,s,indexing='ij'); U=c[0]+T*ax[0]+S*pe[0]; V=c[1]+T*ax[1]+S*pe[1]; return map_coordinates(im,[V,U],order=1).mean(0)
def edge(p,lo,hi): # steepest place, then half height between the plateaus 5 px on each side
    m=(s>=lo)&(s<=hi); g=np.abs(np.gradient(np.convolve(p,np.ones(5)/5,'same'),s)); i=np.where(m)[0][g[m].argmax()]; a,b=p[i-28:i-16].mean(),p[i+16:i+28].mean(); h=(a+b)/2; q=p[i-16:i+17]; x=s[i-16:i+17]; o=np.sign(b-a); return np.interp(h*o,q*o if o>0 else q*o,x) if np.all(np.diff(q*o)>-3) else s[i]
W=[]
for t in range(-36,6,3): p=prof(t); l,r=edge(p,-48,-36),edge(p,34,47); W.append((t,l,r,r-l))
W=pd.DataFrame(W,columns=['t','left','right','w']); print(W.round(1).to_string()); w,ew=W.w.median(),W.w.std()
N=[]
for t in range(58,67,2): p=prof(t,1.5); l,r=edge(p,-30,-12),edge(p,10,26); N.append((t,l,r,r-l))
N=pd.DataFrame(N,columns=['t','left','right','w']); print(N.round(1).to_string()); wn,ewn=N.w.median(),max(N.w.std(),2.)
r=np.random.default_rng(1); n=len(Q.P); o=[]; v0=np.array(__import__('json').load(open('pose.json'))['EXIF +-2 %'])
for b in range(400):
    k=r.integers(0,n,n) if b else np.arange(n); fs=r.uniform(1.0,1.07) if b else 1.05; res=lambda v:np.r_[((Q.proj(v,Q.X[k])[0]-Q.uv[k])/8).ravel(),(v[6]-fs)/.01]; v=least_squares(res,v0,loss='soft_l1').x; y=-35+(r.normal(3,6) if b else 0); R=Ro.from_rotvec(v[:3]); f=v[6]*Q.f0; C=v[3:6]*1000
    def at(px,y): d=R.inv().apply(np.array([(px[0]-1500)/f,(px[1]-2000)/f,1.])); X=C+d*(y-C[1])/d[1]; return X,R.apply(X-C)[2]
    X,z=at(c,y); T,zt=at(c+60*ax,y+58); th=np.degrees(np.arccos((C-X)[1]/np.linalg.norm(C-X))); o.append((f/z,f/zt,*X,th,(w+r.normal(0,1.2)*(b>0))/(f/z),(wn+r.normal(0,ewn)*(b>0))/(f/zt)))
o=np.array(o); L=['px/mm barrel','px/mm neck','x','y','z','view angle','barrel mm','neck mm']; q=np.percentile(o,[16,50,84],0); R=pd.DataFrame(dict(q=L,central=o[0],med=q[1],lo=q[0],hi=q[2])); print(R.round(3).to_string()); R.to_csv('capwidth.csv',index=False)
B=o[:,6]; print('wrap from barrel (OD-21.2)/2: %.2f +- %.2f'%((np.median(B)-21.2)/2,B.std()/2),' from neck (OD-7)/2: %.2f +- %.2f'%((np.median(o[:,7])-7)/2,o[:,7].std()/2)); print('chance of barrel <=23.0:',(B<=23).mean())
