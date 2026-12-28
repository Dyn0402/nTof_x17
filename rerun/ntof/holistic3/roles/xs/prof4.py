"""prof4.py -- the capsule in three more photos, rotated upright, with width profiles -> prof4.png"""
import numpy as np,glob,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image,ImageOps; from scipy.ndimage import map_coordinates
A={'081055216':((795,2445),(280,170),(313,430)),'081059546':((854,2541),(290,150),(302,355)),'081103294':((1033,1690),(307,205),(275,365))}   # crop origin, neck and nose in 600-px crop coordinates (scale 1.2)
fig,ax=plt.subplots(2,3,figsize=(18,15))
for i,(n,(o,a,b)) in enumerate(A.items()):
    im=np.asarray(ImageOps.exif_transpose(Image.open(glob.glob(f'zip/im/*{n}*')[0])).convert('RGB')).astype(float); a,b=[np.array(o)+np.array(q)/1.2 for q in(a,b)]; d=(a-b)/np.linalg.norm(a-b); p=np.array([-d[1],d[0]]); c=(a+b)/2; print(n,'centre',c,'axis',d)
    s=np.arange(-95,95,.25); t=np.arange(-130,130,.25); T,S=np.meshgrid(t,s,indexing='ij'); U=c[0]+T*d[0]+S*p[0]; V=c[1]+T*d[1]+S*p[1]; Z=np.stack([map_coordinates(im[...,k],[V,U],order=1) for k in range(3)],-1)
    ax[0,i].imshow(np.clip(Z[::-1]*2,0,255).astype('uint8'),extent=(s[0],s[-1],t[0],t[-1])); ax[0,i].set_xticks(range(-90,91,10)); ax[0,i].set_yticks(range(-130,131,10)); ax[0,i].grid(alpha=.35); ax[0,i].set_title(n)
    for k,t0 in enumerate(range(-90,100,15)):
        q=Z[abs(t-t0)<3].mean(0); [ax[1,i].plot(s,q[:,j]+k*100,co,lw=1) for j,co in enumerate('rgb')]; ax[1,i].text(-94,k*100+8,t0)
    ax[1,i].set_xticks(range(-90,91,10)); ax[1,i].grid(alpha=.35)
fig.tight_layout(); fig.savefig('prof4.png',dpi=88)
