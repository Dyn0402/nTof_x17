"""aug10.py -- outside diameter of the capsule from three top photos of 10 August (end of production, capsule still in place) NOT used before. The scale is bracketed: chambers' inner square (408.8 mm, y=+220) above the capsule, pipe flange (285 mm, DN200 ISO-F, y=-508) below; focal free.
Second known object, same edge method: the flange itself when its size is left free, and the 24 mm SITEC body in nutcap.py. Corner clicks from c335/c337/c354.png. -> aug10.csv, fig internal aug10_masks.png"""
import sys,glob,numpy as np,pandas as pd; sys.dont_write_bytecode=True; from PIL import Image,ImageOps; from scipy.optimize import least_squares; from scipy.spatial.transform import Rotation as Ro; from scipy.ndimage import label,gaussian_filter; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pose import f0; q=204.4; K=dict(BC=(-q,220,-q),AB=(-q,220,q),AD=(q,220,q),CD=(q,220,-q))
D={'072335924':dict(c=dict(AB=(1666,2859),BC=(809,1464),CD=(2130,619)),fl=(1669,2261,2001,2579),cap=(1886,1965)),
   '072337037':dict(c=dict(AB=(1789,3242),BC=(895,1942),CD=(2042,1060)),fl=(1778,2365,2175,2749),cap=(1940,2250)),
   '072354818':dict(c=dict(AB=(1615,2758),BC=(118,1506),AD=(3043,848)),fl=(1592,None,1666,2295),cap=(1635,1662))}
def pr(v,X): p=Ro.from_rotvec(v[:3]).apply(X-v[3:6]*1000); return np.c_[1500+v[6]*f0*p[:,0]/p[:,2],2000+v[6]*f0*p[:,1]/p[:,2]],p[:,2]
th=np.linspace(0,2*np.pi,181)
def flange(v,yf,R): X=np.c_[v[7]*1000+R*np.cos(th),0*th+yf,v[8]*1000+R*np.sin(th)]; u=pr(v,X)[0]; return u[:,0].min(),u[:,0].max(),u[:,1].min(),u[:,1].max()
def fit(d,yf=-508.,R=142.5,fs=1.03,sf=.03,j=None,freeR=False):
    X=np.array([K[k] for k in d['c']],float); uv=np.array(list(d['c'].values()),float)+(0 if j is None else j[0]); F=[None if a is None else a+(0 if j is None else j[1][i]) for i,a in enumerate(d['fl'])]
    def f(v): g=flange(v,yf,R if not freeR else v[9]*100); return np.r_[((pr(v,X)[0]-uv)/10).ravel(),[(a-b)/4 for a,b in zip(g,F) if b is not None],(v[6]-fs)/sf]
    best=None
    for a in range(0,360,45):
        C=np.array([0,900.,0]); z=np.array([.05,-1,.05]); z/=np.linalg.norm(z); up=np.array([np.cos(np.radians(a)),0,np.sin(np.radians(a))]); x=np.cross(z,up); x/=np.linalg.norm(x); s=least_squares(f,np.r_[Ro.from_matrix([x,np.cross(z,x),z]).as_rotvec(),C/1000,1.03,0,0]if not freeR else np.r_[Ro.from_matrix([x,np.cross(z,x),z]).as_rotvec(),C/1000,1.03,0,0,1.425],x_scale=[.1]*3+[.1]*3+[.03]+[.05]*(2+freeR))
        if best is None or s.cost<best.cost: best=s
    return best
def mask(n,c,s=75):
    im=np.asarray(ImageOps.exif_transpose(Image.open(glob.glob(f'../photos/2026-12-26_zip/*{n}*')[0])).convert('RGB')).astype(float); return im[c[1]-s:c[1]+s,c[0]-s:c[0]+s]
r=np.random.default_rng(0); rows=[]; fig,ax=plt.subplots(1,3,figsize=(15,5.2))
W={}
for i,(n,d) in enumerate(D.items()):
    A=mask(n,d['cap']); g=gaussian_filter(A.mean(2),.6); o=[]
    ax[i].imshow(np.clip(A*1.5,0,255).astype('uint8'))
    for t in (55,65,75,85): m=g<t; l,_=label(m); k=l[75,75]; m=(l==k)&(k>0); 
    # caliper: for each angle, profile across, edges at half height between inside and outside, both sides; use rows of the barrel
    from scipy.ndimage import map_coordinates; res=[]
    for a in np.arange(-60,61,2.):
        c,s=np.cos(np.radians(a)),np.sin(np.radians(a)); S=np.arange(-65,65,.25); T=np.arange(-12,12.1,2.); w=[]
        for tt in T:
            pz=map_coordinates(g,[75+tt*c+S*s,75-tt*s+S*c],order=1); inn=np.median(pz[abs(S)<25]); e=[]
            for sg in(-1,1):
                L=pz[S*sg>0] if sg>0 else pz[S*sg>0][::-1]; x=np.arange(len(L))*.25; dg=np.gradient(L); k=np.argmax(dg*((x>30)&(x<52))); hi=np.max(L[k:k+20]); lo=np.min(L[max(0,k-20):k+1]); h=(hi+lo)/2; jx=np.where(L[max(0,k-20):k+20]>h)[0]; e.append(x[max(0,k-20)+jx[0]] if len(jx) else np.nan)
            w.append(sum(e))
        res.append((a,np.nanmedian(w),np.nanstd(w)))
    res=np.array(res); b=res[np.argmin(res[:,1])]; W[n]=b; print(n,'caliper: angle %.0f width %.1f px, spread %.1f'%tuple(b),' at +-6 deg',res[abs(res[:,0]-b[0])==6][:,1].round(1))
    c,s=np.cos(np.radians(b[0])),np.sin(np.radians(b[0])); [ax[i].plot([75+sg*b[1]/2*c-t*s for t in(-25,25)],[75+sg*b[1]/2*s+t*c for t in(-25,25)],'c') for sg in(-1,1)]; ax[i].set_title(f'{n} width {b[1]:.1f}')
fig.tight_layout(); fig.savefig('aug10_masks.png',dpi=80)
import json; json.dump({k:list(map(float,v)) for k,v in W.items()},open('aug10_w.json','w'))
for n,d in D.items():
    b=fit(d); fr=fit(d,freeR=True); v=b.x; g=flange(v,-508.,142.5); cap=np.array([[-14.,-36,-8.]]); u,z=pr(v,cap); print(n,'cost %.2f'%b.cost,'f/EXIF %.3f'%v[6],'cam',(v[3:6]*1000).round(0),'flange centre',(v[7:9]*1000).round(0),'corner res',np.hypot(*(pr(v,np.array([K[k] for k in d['c']],float))[0]-np.array(list(d['c'].values()))).T).round(1),'| capsule projected',u.round(0),'seen',d['cap'],'px/mm %.3f'%(v[6]*f0/z[0]),'| flange diameter if free %.1f'%(fr.x[9]*200))
    o=[]
    for k in range(60):
        s=fit(d,yf=-508+r.normal(0,10),R=142.5+r.normal(0,.5),fs=1.03+r.normal(0,.01),j=(r.normal(0,8,(3,2)),r.normal(0,3,4))).x; z=pr(s,cap+r.normal(0,7,3))[1][0]; o.append((z/(s[6]*f0),s[6]))
    o=np.array(o); rows.append(dict(photo='0810_'+n,mm_per_px=o[:,0].mean(),err=o[:,0].std()/o[:,0].mean(),f=v[6]))
R=pd.DataFrame(rows); R['width_px']=[W[k][1] for k in D]; R['OD']=R.width_px*R.mm_per_px; R['e_OD']=np.hypot(R.err*R.OD,1.5*R.mm_per_px); print(R.round(4).to_string()); R.to_csv('aug10.csv',index=False)
