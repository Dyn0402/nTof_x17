"""img2.py -- off-capsule capture tracks in the data: map of the slope asymmetry and images at the depth of candidate sources; late (12B + constant) map as control for efficiency. Prints peaks above mixing with |px|>40 excluded"""
import numpy as np,pandas as pd; ME='/media/ucla/work/ntof_pass2/holistic10/offcap10/'; q=pd.read_parquet(ME+'sample.parquet'); r=np.random.default_rng(0)
# local peak search: image at depth d in 20 mm cells, background = mean of the ring of cells 3-5 away; sources give the same place in even and odd runs
from scipy.ndimage import convolve
yy,xx=np.mgrid[-5:6,-5:6]; R=np.hypot(yy,xx); K=((R>=3)&(R<=5)).astype(float); O=[]
for a in 'AC':
    d=q[(q.arm==a)&(q.late==0)]; l=q[(q.arm==a)&(q.late==1)&q.off]; d=d[d.off]
    for D in(28,60,100,150,200,300,400,480,700,1000):
        w=20. if D<=240 else 20*D/240; L=440 if D<300 else 300+D*.55; B=np.arange(-L,L+w,w); im=lambda s,p=1:np.histogram2d(s.x_local-D*s.tanx,s.y_local-D*s.tany,(B,B),weights=s.W**p)[0]
        h,v=im(d),im(d,2); hl=im(l); hl*=h.sum()/hl.sum(); c=(B[1:]+B[:-1])/2; X,Y=np.meshgrid(c,c,indexing='ij'); V=((abs(X-(5.7 if a=='A' else 27.6))>40+w)&(h>.25*np.quantile(h[h>0],.8))).astype(float); nb=lambda t:convolve(t*V,K,mode='constant')/np.maximum(convolve(V,K,mode='constant'),1); bg=nb(h); z=(h-bg)/np.sqrt(v+(.05*bg)**2+1); ok=(convolve(V,K,mode='constant')>.55*K.sum())&(V>0); e,o=[im(d[(d.nrun%2)==k]) for k in(0,1)]; be,bo=[nb(t) for t in(e,o)]
        m=ok; bl=nb(hl); rl=hl/np.maximum(bl,1e-9)-1
        if not m.any(): continue
        i=np.argmax(np.where(m,z,-99)); i=np.unravel_index(i,z.shape); O.append(dict(arm=a,D=D,x=c[i[0]],y=c[i[1]],z=z[i],excess=h[i]/bg[i]-1,late=rl[i],even=e[i]/be[i]-1,odd=o[i]/bo[i]-1,cells=m.sum(),zmin=np.where(m,z,99).min(),rms=z[m].std(),share=(h[i]-bg[i])/h.sum()))
O=pd.DataFrame(O); O.to_csv(ME+'peaks.csv',index=False); print(O.round(3).to_string())
