# skyline and overburden (g/cm2) per azimuth and elevation, seen from the station at building 380. Copernicus beyond 1.5 km (and where there is no swisstopo), swissALTI3D 2 m to 1.5 km. Trees and buildings not included.
import numpy as np, sys
H=float(sys.argv[1]) if len(sys.argv)>1 else 454.4      # station height (m), 1.51 above the floor
SOIL=2.0; ROCK=2.6
c=np.load('dem/cop.npz'); LAT,LON=46.234943,6.045047; mlat=111180.; mlon=111320*np.cos(np.radians(LAT))
def bil(z,i,j):
    i=np.clip(i,0,z.shape[0]-1.001); j=np.clip(j,0,z.shape[1]-1.001); a=i.astype(int); b=j.astype(int); u=i-a; v=j-b
    return z[a,b]*(1-u)*(1-v)+z[a+1,b]*u*(1-v)+z[a,b+1]*(1-u)*v+z[a+1,b+1]*u*v
Z=c['z']; la,lo=c['lat'],c['lon']
def cop(x,y): return bil(Z,(la[0]-(LAT+y/mlat))/(la[0]-la[1]),(LON+x/mlon-lo[0])/(lo[1]-lo[0]))
d=np.load('dem/dtm2.npz'); D=d['z']; e0,n0=float(d['e0']),float(d['n0'])
from pyproj import Transformer
T=Transformer.from_crs(4326,2056,always_xy=True); p=T.transform(LON,LAT); q=T.transform(LON,LAT+.001); g=np.arctan2(q[0]-p[0],q[1]-p[1])   # grid bearing of true north
def dtm(x,y):
    X=x*np.cos(g)+y*np.sin(g); Y=-x*np.sin(g)+y*np.cos(g); return bil(D,(n0-(p[1]+Y))/2-.5,((p[0]+X)-e0)/2-.5)
R=6371e3
az=np.arange(0,360,1.); el=np.arange(0.,30.01,.25)
r1=np.arange(3.0,1500,.5); r2=np.arange(1500,52000,20.)
sky=np.zeros(len(az)); skyd=np.zeros(len(az)); X=np.zeros((len(az),len(el))); near=np.zeros_like(X)
for i,a in enumerate(np.radians(az)):
    z1=dtm(r1*np.sin(a),r1*np.cos(a)); bad=z1<0; z1=np.where(bad,cop(r1*np.sin(a),r1*np.cos(a)),z1); z2=cop(r2*np.sin(a),r2*np.cos(a))
    h2=z2-r2**2/2/R; t=np.degrees(np.arctan2(h2-H,r2)); k=t.argmax(); sky[i]=t[k]; skyd[i]=r2[k]
    h1=z1-r1**2/2/R
    for j,e in enumerate(np.tan(np.radians(el))):
        near[i,j]=(h1>H+r1*e).sum()*.5*100*SOIL; X[i,j]=near[i,j]+(h2>H+r2*e).sum()*20*100*ROCK
np.savez('sky%s.npz'%(sys.argv[2] if len(sys.argv)>2 else ''),az=az,el=el,sky=sky,skyd=skyd,X=X,near=near)
print('grid bearing of north',np.degrees(g))
for a in list(range(55,125,10))+list(range(235,306,5)): print(a,'skyline %.2f deg at %.1f km'%(sky[a],skyd[a]/1e3),' near soil mwe at el 0 2 4 6 8 10 15:',np.round(near[a,[0,8,16,24,32,40,60]]/100,1))
