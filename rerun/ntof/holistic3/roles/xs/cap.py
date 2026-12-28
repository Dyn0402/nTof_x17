"""cap.py -- capsule in the photo, rotated so that its axis is vertical, enlarged, with colour profiles across the barrel and neck -> cap_zoom.png, cap_prof.png"""
import numpy as np,json,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image,ImageOps; from scipy.ndimage import map_coordinates
im=np.asarray(ImageOps.exif_transpose(Image.open('ph/2026-12-26_zip/PXL_20260722_081100684.jpg')).convert('RGB')).astype(float)
c=np.array([1508.,2475.]); ang=np.radians(2.)   # axis direction in the image, from the outline
ax=np.array([np.sin(ang),-np.cos(ang)]); pe=np.array([np.cos(ang),np.sin(ang)])
s=np.arange(-90,90,.25); t=np.arange(-85,95,.25); T,S=np.meshgrid(t,s,indexing='ij'); U=c[0]+T*ax[0]+S*pe[0]; V=c[1]+T*ax[1]+S*pe[1]
Z=np.stack([map_coordinates(im[...,k],[V,U],order=1) for k in range(3)],-1)[::-1]
fig,a=plt.subplots(1,2,figsize=(17,9)); a[0].imshow(np.clip(Z*1.8,0,255).astype('uint8'),extent=(s[0],s[-1],t[0],t[-1])); a[0].set_xticks(range(-90,91,10)); a[0].set_yticks(range(-80,91,10)); a[0].grid(alpha=.35)
Z=Z[::-1]
for k,t0 in enumerate((-40,-30,-20,-10,0,10,20,52,58)):
    m=abs(t-t0)<4; p=Z[m].mean(0); 
    for q,col in zip(range(3),'rgb'): a[1].plot(s,p[:,q]+k*120,col,lw=1)
    a[1].text(-88,k*120+10,f't={t0}')
a[1].set_xticks(range(-90,91,10)); a[1].grid(alpha=.35); fig.tight_layout(); fig.savefig('cap_prof.png',dpi=95)
