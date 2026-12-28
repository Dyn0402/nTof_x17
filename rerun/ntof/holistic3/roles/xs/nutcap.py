"""nutcap.py -- capsule and SITEC body in ONE photo (0810_073846167, 10 August, the capsule hangs below the SITEC body on the same tube): straightened images with width scales -> nutcap.png, and depth ratio for a vertical line"""
import sys,numpy as np,glob; sys.dont_write_bytecode=True; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/ear2_room'); from photo import Cam,poses
from PIL import Image,ImageOps; from scipy.ndimage import map_coordinates; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
im=np.asarray(ImageOps.exif_transpose(Image.open(glob.glob('../photos/2026-12-26_zip/*0810_073846167*')[0])).convert('RGB')).astype(float); k=2.415
C=Cam(poses()['0810_073846167'],(3000,4000)); print('f px',C.f)
def P(o,a): return np.array(o)+np.array(a)/k
cap=(P((1522,2367),(437,285)),P((1522,2367),(490,780))); nut=(P((1307,972),(1400-966,330)),P((1307,972),(1520-966,640)))
def ray(p): d=C.ray(*p); h=np.hypot(d[0],d[2]); fw=C.R[2]; return d/h, (d/h)@fw
cn=ray((nut[0]+nut[1])/2); cc=ray((cap[0]+cap[1])/2); print('nut ray',cn[0].round(3),'cap ray',cc[0].round(3)); print('depth cap/nut, same horizontal distance: %.4f'%(cc[1]/cn[1])); print('bearing difference deg',np.degrees(np.arctan2(cn[0][0],cn[0][2])-np.arctan2(cc[0][0],cc[0][2])).round(2))
fig,ax=plt.subplots(2,2,figsize=(17,17))
for i,(n,(a,b)) in enumerate((('capsule',cap),('nut',nut))):
    d=(a-b)/np.linalg.norm(a-b); p=np.array([-d[1],d[0]]); c=(a+b)/2; L=np.linalg.norm(a-b); vd=C.ray(*c); print(n,'centre',c.round(0),'length px %.1f'%L,'axis',d.round(3))
    s=np.arange(-60,60,.2); t=np.arange(-L/2-25,L/2+25,.2); T,S=np.meshgrid(t,s,indexing='ij'); Z=np.stack([map_coordinates(im[...,j],[c[1]+T*d[1]+S*p[1],c[0]+T*d[0]+S*p[0]],order=1) for j in range(3)],-1)
    ax[0,i].imshow(np.clip(Z[::-1]*1.3,0,255).astype('uint8'),extent=(s[0],s[-1],t[0],t[-1]),aspect='equal'); ax[0,i].set_xticks(range(-60,61,5)); ax[0,i].set_yticks(range(int(t[0])//10*10,int(t[-1])+1,10)); ax[0,i].grid(alpha=.3); ax[0,i].tick_params(axis='x',labelsize=7)
    for q,t0 in enumerate(np.linspace(t[0]+10,t[-1]-10,14)):
        z=Z[abs(t-t0)<2].mean(0); [ax[1,i].plot(s,z[:,j]+q*150,col,lw=1) for j,col in enumerate('rgb')]; ax[1,i].text(-59,q*150+8,f'{t0:.0f}')
    ax[1,i].set_xticks(range(-60,61,5)); ax[1,i].grid(alpha=.3); ax[1,i].tick_params(axis='x',labelsize=7); np.savez(f'nc_{n}.npz',Z=Z,s=s,t=t)
fig.tight_layout(); fig.savefig('nutcap.png',dpi=95)
