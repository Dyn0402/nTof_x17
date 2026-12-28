"""thick.py: vertical luminance profiles across the front edge of plate and disc (Nov, May) at native pixels; dark-band width between half levels"""
import glob,sys,numpy as np
from PIL import Image,ImageOps
from scipy.ndimage import map_coordinates
B='/media/ucla/work/ntof_pass2/holistic3/photos_new/full/'
def load(p): return np.asarray(ImageOps.exif_transpose(Image.open([f for f in glob.glob(B+'*') if p in f][0])),float).mean(2)
def band(prof,y,ysub,lo,hi):
    """dark band minimum in [lo,hi]; edges at half between min and side plateaus (max within 6 px either side)"""
    m=(y>=lo)&(y<=hi); i=np.where(m)[0][prof[m].argmin()]; mn=prof[i]; w=int(5/ysub)
    up=prof[max(0,i-w):i].max(); dn=prof[i:i+w].max(); a=i
    while prof[a]<(mn+up)/2: a-=1
    b=i
    while prof[b]<(mn+dn)/2: b+=1
    ya=y[a]+ysub*((mn+up)/2-prof[a])/(prof[a+1]-prof[a]); yb=y[b-1]+ysub*((mn+dn)/2-prof[b-1])/(prof[b]-prof[b-1]); return ya,yb,mn,up,dn
def prof(im,x,y,slope,hw=3):
    xs=np.arange(-hw,hw+.1,1); return np.mean([map_coordinates(im,[y+slope*d,np.full(len(y),x+d)],order=1) for d in xs],0)
# (photo, name, x range in 4x crop, y of band in crop at two x, crop offset)
J=[('1130_100240330',(2580,1560),'plate front right',(1000,528),(1700,452)),('1130_100240330',(2580,1560),'plate front left',(300,372),(900,512)),('1130_100240330',(2580,1560),'disc rim',(800,398),(1050,404)),
('0515_142444644',(1330,1760),'plate front left',(250,376),(700,474)),('0515_142444644',(1330,1760),'plate front right',(1150,470),(1550,405)),('0515_142444644',(1330,1760),'disc rim',(990,350),(1300,335))]
if __name__=='__main__':
  for ph,(ox,oy),nm,a,b in J:
    im=load(ph); s=(b[1]-a[1])/(b[0]-a[0]); W=[]
    for xc in np.linspace(a[0],b[0],25):
        x=ox+xc/4; y0=oy+(a[1]+s*(xc-a[0]))/4; y=np.arange(y0-9,y0+9,.1); p=prof(im,x,y,s)
        try: r=band(p,y,.1,y0-3,y0+3); W.append((r[1]-r[0],*r[2:]))
        except Exception: pass
    W=np.array(W); w=W[:,0]*np.cos(np.arctan(s)); print(ph,nm,'n',len(W),'dark band px median %.2f (16-84 %.2f-%.2f) levels min %.0f up %.0f down %.0f'%(np.median(w),*np.quantile(w,[.16,.84]),*np.median(W[:,1:],0)))
  # disc rim: distance top-edge (steepest fall) to bottom (steepest rise) ; Feb plate
  for ph,(ox,oy),nm,a,b in (('1130_100240330',(2780,1650),'disc rim',(300/9,45/9),(1000/9,48/9)),('0515_142444644',(1520,1830),'disc rim',(550/9,115/9),(1100/9,105/9))):
    im=load(ph); W=[]
    for xc in np.linspace(a[0],b[0],25):
        x=ox+xc; y0=oy+a[1]+(b[1]-a[1])*(xc-a[0])/(b[0]-a[0]); y=np.arange(y0-5,y0+18,.1); p=prof(im,x,y,0.); g=np.gradient(p,.1); i=g[:80].argmin(); j=i+60+g[i+60:i+150].argmax(); W.append(y[j]-y[i])
    print(ph,nm,'steepest-to-steepest px %.2f (%.2f-%.2f)'%(np.median(W),*np.quantile(W,[.16,.84])))
