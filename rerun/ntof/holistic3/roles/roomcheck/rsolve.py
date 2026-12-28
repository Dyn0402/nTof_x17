"""rsolve.py name : camera pose from points and vertical/other 3D lines (clicks in clicks/<name>.py). Saves poses.json, prints residuals in mm at the object."""
import sys,json,os; sys.path.insert(0,'model'); os.environ.setdefault('EAR2_PHOTOS','ph')
import numpy as np, runpy
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
import photo
def run(n,pts,lns,c0,look,sig=4,sf=.01,fc=1,verb=1,circ=(),vert=()):
    w,h=photo.small(n).size; v0=photo.vfov_exif(n); f0=h/2/np.tan(np.radians(v0)/2)
    U=np.array([p[:2] for p in pts],float).reshape(-1,2); X=np.array([p[2:5] for p in pts],float).reshape(-1,3)
    LU=np.array([l[:2] for l in lns],float).reshape(-1,2); LX=np.array([l[2:5] for l in lns],float).reshape(-1,3); LD=np.array([l[5:8] for l in lns],float).reshape(-1,3)
    def pr(v,X): q=Ro.from_rotvec(v[:3]).apply(X-v[3:6]*1000); z=np.maximum(q[:,2],1); a=q[:,:2]/z[:,None]; return np.array([w/2,h/2])+v[6]*f0*a*(1+v[7]*(a**2).sum(1))[:,None],q[:,2]
    def ld(v):
        if not len(LU): return np.zeros(0)
        # plane through camera and 3D line; distance of the clicked pixel from the projected line
        R=Ro.from_rotvec(v[:3]); a=R.apply(LX-v[3:6]*1000); d=R.apply(LD); nn=np.cross(a,d); f=v[6]*f0
        l=np.c_[nn[:,0]/f,nn[:,1]/f,nn[:,2]]; uv=(LU-[w/2,h/2])/f; k=uv.copy()
        for _ in range(12): k=uv/(1+v[7]*(k**2).sum(1))[:,None]
        uv=k*f; return (l[:,0]*uv[:,0]+l[:,1]*uv[:,1]+l[:,2])/np.hypot(l[:,0],l[:,1])
    CU=np.array([c[:6] for c in circ],float).reshape(-1,6)
    def cd(v):                      # pixel ray on the plane y: distance from the circle, turned into px
        if not len(CU): return np.zeros(0)
        f=v[6]*f0; p=(CU[:,:2]-[w/2,h/2])/f; k=p.copy()
        for _ in range(12): k=p/(1+v[7]*(k**2).sum(1))[:,None]
        R=Ro.from_rotvec(v[:3]); d=R.inv().apply(np.c_[k,np.ones(len(k))]); c=v[3:6]*1000; t=(CU[:,3]-c[1])/np.where(abs(d[:,1])<1e-3,-1e-3,d[:,1]); X=c+d*t[:,None]
        rr=np.hypot(X[:,0]-CU[:,2],X[:,2]-CU[:,4])-CU[:,5]; return np.clip(rr*f/np.maximum(t,300),-300,300)
    VU=np.array([c[:4] for c in vert],float).reshape(-1,4)
    def vd(v):                      # vertical edge clicked at two pixels, position unknown: distance of pixel 2 from the image of the vertical through pixel 1
        if not len(VU): return np.zeros(0)
        n=Ro.from_rotvec(v[:3]).apply([0,1,0]); f=v[6]*f0; a=VU[:,:2]-[w/2,h/2]; b=VU[:,2:]-[w/2,h/2]
        d=np.c_[n[0]*f-n[2]*a[:,0],n[1]*f-n[2]*a[:,1]]; d/=np.linalg.norm(d,axis=1)[:,None]; e=b-a; return e[:,0]*d[:,1]-e[:,1]*d[:,0]
    def res(v): u,z=pr(v,X); return np.r_[((u-U)/sig).ravel(),np.minimum(z-50,0),ld(v)/sig,cd(v)/sig,vd(v)/sig,(v[6]-fc)/sf,v[7]/.03]
    best=None; rng=np.random.default_rng(0)
    for i in range(60):
        c=np.array(c0,float)+rng.normal(size=3)*(0 if i==0 else 300); lk=np.array(look,float)+rng.normal(size=3)*(0 if i==0 else 200)
        R=photo.Cam(dict(cam=c,look_at=lk,up=[0,1,.01],vfov_deg=v0),(w,h)).R
        s=least_squares(res,np.r_[Ro.from_matrix(R).as_rotvec(),c/1000,fc,0],loss='soft_l1',max_nfev=200)
        if best is None or s.cost<best.cost-1e-6: best=s
    v=best.x; u,z=pr(v,X); R=Ro.from_rotvec(v[:3]).as_matrix(); C=v[3:6]*1000; e=np.sqrt(np.diag(np.linalg.pinv(best.jac.T@best.jac)))[3:6]*1000
    q=dict(photo=n,cam=[round(float(x),1) for x in C],look_at=[round(float(x),1) for x in C+R[2]*1500],up=[round(float(-x),4) for x in R[1]],k1=round(float(v[7]),4),vfov_deg=round(float(np.degrees(2*np.arctan(h/2/(f0*v[6])))),2),quality='solved',rms_px=round(float(np.sqrt(np.mean(np.r_[(u-U).ravel(),ld(v),cd(v),vd(v)]**2))),2))
    print(json.dumps(q)); print('f/EXIF %.3f k1 %.4f cam +- %s'%(v[6],v[7],np.round(e)))
    if verb:
        for p,d,zz in zip(pts,u-U,z): print('  pt',(p[5] if len(p)>5 else ''),np.round(d,1),'px  =',np.round(np.hypot(*d)*zz/f0),'mm')
        for l,d in zip(circ,cd(v)): print('  ci',l[6],np.round(d,1),'px')
        for l,d in zip(vert,vd(v)): print('  ve',l[4],np.round(d,1),'px')
        for l,d in zip(lns,ld(v)): print('  ln',(l[8] if len(l)>8 else ''),np.round(d,1),'px')
    return q
if __name__=='__main__':
    n=sys.argv[1]; g=runpy.run_path(f'clicks/{n}.py'); q=run(n,g['pts'],g['lns'],g['c0'],g['look'],circ=g.get('circ',()),vert=g.get('vert',()),**g.get('kw',{}))
    f='poses.json'; L=[r for r in (json.load(open(f)) if os.path.exists(f) else []) if r['photo']!=n]+[q]; json.dump(L,open(f,'w'),indent=1)
