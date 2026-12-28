"""od_refit.py -- check of od4.py with poses that do NOT use ear2_room: each camera is solved from the inner top corners of the chambers (y=220 mm, +-204.4 mm) clicked by eye in corners_*.png (+-12 px), focal = EXIF x 1.03 +- 0.03.
Monte Carlo over clicks, focal length, width reading (+-3 px) and capsule position (+-10 mm). -> od_refit.csv"""
import numpy as np,pandas as pd; from scipy.optimize import least_squares; from scipy.spatial.transform import Rotation as Ro; from od4 import C,M; from pose import f0
q=204.4; K={'BC':(-q,220,-q),'AB':(-q,220,q),'AD':(q,220,q),'CD':(q,220,-q)}
U={'081055216':dict(BC=(790,1195),CD=(2483,1733),AD=(1736,3763)),'081059546':dict(BC=(1115,1415),CD=(2466,2200),AD=(1315,3820)),'081103294':dict(BC=(337,804),AB=(732,2546),CD=(1954,670),AD=(2713,2026))}
def pr(v,X): p=Ro.from_rotvec(v[:3]).apply(X-v[3:6]*1000); return np.c_[1500+v[6]*f0*p[:,0]/p[:,2],2000+v[6]*f0*p[:,1]/p[:,2]],p[:,2]
r=np.random.default_rng(3); rows=[]; D={}
for n,u in U.items():
    X=np.array([K[k] for k in u],float); uv=np.array(list(u.values()),float); c=C[n]; v0=np.r_[Ro.from_matrix(c.R).as_rotvec(),np.array(c.c)/1000,1.03]
    def fit(uv,fs): return least_squares(lambda v:np.r_[((pr(v,X)[0]-uv)/12).ravel(),(v[6]-fs)/.005],v0).x
    b=fit(uv,1.03); print(n,'residual px',np.hypot(*(pr(b,X)[0]-uv).T).round(1),'camera',(b[3:6]*1000).round(0)); cap=np.array([-14.,-37,-9.])
    print('   barrel seen',M[n]['bar'].round(0),'projected',pr(b,cap[None])[0][0].round(0)); o=[]
    for k in range(400):
        v=fit(uv+r.normal(0,12,uv.shape),r.normal(1.03,.03)); z=pr(v,(cap+r.normal(0,10,3))[None])[1][0]; o.append((M[n]['w']+r.normal(0,3))*z/(v[6]*f0))
    D[n]=o; rows.append(dict(photo=n,OD=np.mean(o),err=np.std(o)))
rows.append(dict(photo='081100684',OD=24.83,err=.6)); R=pd.DataFrame(rows); w=1/R.err**2; m=(R.OD*w).sum()/w.sum(); print(R.round(2).to_string()); print('weighted %.2f +- %.2f, chi2 %.1f for 3; plain mean %.2f, scatter/2 %.2f'%(m,w.sum()**-.5,(((R.OD-m)/R.err)**2).sum(),R.OD.mean(),R.OD.std()/2)); R.to_csv('od_refit.csv',index=False)
