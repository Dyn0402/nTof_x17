# own skyline from skadi/SRTM 1 arc second tiles (AWS terrain tiles), spherical earth with refraction-free light... muon straight line; no swisstopo, no soil model near the hall
import numpy as np,gzip
T={}
for la in(45,46):
    for lo in(5,6): T[la,lo]=np.frombuffer(gzip.open(f'dem/N{la}E{lo:03d}.hgt.gz').read(),'>i2').reshape(3601,3601).astype('f4')
LA,LO=46.234943,6.045047; R=6371.0088e3; H=454.4
def z(lat,lon):
    la=np.floor(lat).astype(int); lo=np.floor(lon).astype(int); o=np.zeros(len(lat))
    for k,t in T.items():
        m=(la==k[0])&(lo==k[1]); i=(k[0]+1-lat[m])*3600; j=(lon[m]-k[1])*3600; a=np.minimum(i.astype(int),3599); b=np.minimum(j.astype(int),3599); u=i-a; v=j-b
        o[m]=t[a,b]*(1-u)*(1-v)+t[a+1,b]*u*(1-v)+t[a,b+1]*(1-u)*v+t[a+1,b+1]*u*v
    return o
r=np.arange(1000,48000,25.); az=np.arange(0,360,1.); el=np.arange(0,30.01,.25); f=np.radians(LA); s=r/R; S=np.zeros(360); D=np.zeros(360); X=np.zeros((360,len(el)))
print('ground at station (DSM)',z(np.array([LA]),np.array([LO])))
for i,a in enumerate(np.radians(az)):
    la=np.arcsin(np.sin(f)*np.cos(s)+np.cos(f)*np.sin(s)*np.cos(a)); lo=np.radians(LO)+np.arctan2(np.sin(a)*np.sin(s)*np.cos(f),np.cos(s)-np.sin(f)*np.sin(la))
    h=z(np.degrees(la),np.degrees(lo)); h=np.where(h<-100,0,h); e=np.degrees(np.arctan2((R+h)*np.cos(s)-(R+H),(R+h)*np.sin(s))); k=e.argmax(); S[i]=e[k]; D[i]=r[k]
    X[i]=[(e>q).sum()*25*100*2.65/np.cos(np.radians(q)) for q in el]
j=np.load('../jura/sky.npz'); w=np.r_[245:299]; ee=np.r_[65:119]; print('difference to jura skyline west mean %.2f rms %.2f; east %.2f %.2f'%((S-j['sky'])[w].mean(),(S-j['sky'])[w].std(),(S-j['sky'])[ee].mean(),(S-j['sky'])[ee].std()))
print([(int(a),round(S[a],2),round(D[a]/1e3,1)) for a in range(240,306,10)]); np.savez('sky.npz',az=az,el=el,sky=S,X=X)
