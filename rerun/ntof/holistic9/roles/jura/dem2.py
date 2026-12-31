import rasterio,numpy as np,glob
from rasterio.merge import merge
E0,N0=2492501.6,1121345.9
r=[rasterio.open(f) for f in glob.glob('dem/swisssurface3d*.tif')]; a,T=merge(r,bounds=(E0-700,N0-700,E0+700,N0+700),nodata=-9999); np.savez('dem/dsm05.npz',z=a[0].astype('f4'),e0=T.c,n0=T.f,d=.5)
q=[rasterio.open(f) for f in glob.glob('dem/swissalti3d*.tif')]; b,U=merge(q,nodata=-9999); np.savez('dem/dtm2.npz',z=b[0].astype('f4'),e0=U.c,n0=U.f,d=2.)
c,V=merge(q,bounds=(E0-700,N0-700,E0+700,N0+700),nodata=-9999); print(a.shape,b.shape,U)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z=a[0]; z=np.where(z<0,np.nan,z)
f,ax=plt.subplots(1,3,figsize=(24,8))
for x,(w,lo,hi) in zip(ax,((700,430,475),(180,440,470),(40,440,470))):
    m=x.imshow(z,extent=(-700,700,-700,700),cmap='terrain',vmin=lo,vmax=hi); x.set_xlim(-w,w);x.set_ylim(-w,w);x.plot(0,0,'r+',ms=14);plt.colorbar(m,ax=x);x.grid(alpha=.3)
    for az in(240,270,285,300,60,90,120): x.plot([0,w*np.sin(np.radians(az))],[0,w*np.cos(np.radians(az))],'k-',lw=.4)
plt.tight_layout();plt.savefig('map_near.png',dpi=60)
t=b[0]; j=int((E0-U.c)/2);i=int((U.f-N0)/2); print('DTM at site',t[i-3:i+4:2,j-4:j+5:2]); k=z[1400-20:1400+21:4,1400-20:1400+21:4]; print(np.round(k,1))
