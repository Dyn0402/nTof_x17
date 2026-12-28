"""pose.py -- camera pose of photo 0722_081100684 from the top corners of the four chambers (plane y=220 mm, known drawing), focal length within 2 % of EXIF; px per mm at the capsule. -> pose.json"""
import numpy as np,json; from scipy.optimize import least_squares; from scipy.spatial.transform import Rotation as Ro
P=[ # u,v (full resolution 3000x4000), x,z
(1257,1235,-204.1,-204.6),(360,2485,-204.1,204.6),(2297,3415,204.1,204.6),(2725,1789,204.1,-204.6),
(178,2413,-236.35,204.6),(88,2531,-236.35,239.6),(2294,3445,203.65,209.6),(2252,3623,203.65,239.6),(2257,3600,204.1,235.5),(2297,3605,209.1,235.5),
(2747,1796,209.1,-204.5),(2867,1819,237.3,-209.6),(2877,1731,237.3,-239.6),(1317,1145,-204.1,-235.75),(1302,1135,-209.1,-235.75),(1205,1095,-239.6,-235.75),(315,2465,-209.1,204.25),(188,2405,-239.6,204.25)]
P=np.array(P,float); uv=P[:,:2]; X=np.c_[P[:,2],0*P[:,0]+220,P[:,3]]; f0=24/43.267*np.hypot(3000,4000); 
def proj(v,X): q=Ro.from_rotvec(v[:3]).apply(X-v[3:6]*1000); return np.c_[1500+v[6]*f0*q[:,0]/q[:,2],2000+v[6]*f0*q[:,1]/q[:,2]],q[:,2]
def fit(sf,use=slice(None),fs=1.):
    res=lambda v:np.r_[((proj(v,X[use])[0]-uv[use])/8).ravel(),(v[6]-fs)/sf]; best=None; r=np.random.default_rng(0)
    for k in range(40):
        C=np.array([r.uniform(-300,500),r.uniform(600,1300),r.uniform(0,900)]); g=np.array([0,0,0])-C; g/=np.linalg.norm(g); a=np.cross(g,[0,1,.01]); a/=np.linalg.norm(a); s=least_squares(res,np.r_[Ro.from_matrix([a,np.cross(g,a),g]).as_rotvec(),C/1000,fs],loss='soft_l1')
        if best is None or s.cost<best.cost: best=s
    return best
if __name__=='__main__':
    out={}
    for n,sf,fs in(('EXIF +-2 %',.02,1.),('free',1,1.),('fixed 0.98',1e-4,.98),('fixed 1.02',1e-4,1.02)):
        s=fit(sf,fs=fs); u,z=proj(s.x,X); d=np.hypot(*(u-uv).T); cap=np.array([[-12.2,-35,-5.7]]); q,zc=proj(s.x,cap); fl,zf=proj(s.x,np.array([[0,-508.,0]])); print(n,'f',s.x[6].round(3),'cam',(s.x[3:6]*1000).round(0),'rms',np.sqrt((d**2).mean()).round(1),'max',d.max().round(1),d.round(0),'capsule at',q.round(0),'depth',zc.round(0),'px/mm',(s.x[6]*f0/zc).round(3),'pipe flange at',fl.round(0),(s.x[6]*f0/zf).round(3)); out[n]=s.x.tolist()
    json.dump(out,open('pose.json','w'))
