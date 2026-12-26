"""clos.py -- closure of the pose fit (tracks, four chambers) with b12prod: 6 pose parameters + beam width free; pseudo-data and model use different Geant4 files; every point has a TRUE offset. -> clos_*.csv"""
import sys,time,pickle; import posefit as PF; from posefit import *
X=dict(A=8.6,C=10.9,D=9.5,B=10.); REF6={**C0,'bx':C0['x']+6.,'bz':C0['z']+0.}
def fit7(M,data,start=(-14,-7,-.05,.1,-5.5,-4),wid=1.,free=True,arms='ACDB',rate=None,ew=None):
    """as posefit.fit with the beam width as 7th parameter"""
    M.wid=wid; M0={a:M.curve(a,start) for a in arms}; L={}
    for a in arms: e2=data[a][:,1]**2+M0[a][:,1]**2; k=np.isfinite(e2)&(HH<20); L[a]=(k,np.linalg.inv(np.linalg.cholesky(cov(np.where(k,e2,1.),a)[np.ix_(k,k)])))
    def res(q):
        M.wid=q[6] if free else wid; 
        if rate is not None: rate.wid=M.wid
        r=[L[a][1]@(M.curve(a,q[:6])[:,0]-data[a][:,0])[L[a][0]] for a in arms]
        if rate is not None: r.append(rate(q[:6]))
        return np.nan_to_num(np.concatenate(r))
    st=np.array([1.,1.,.03,.03,1.5,1.5,.15][:7 if free else 6]); p0=np.r_[start,wid][:len(st)]/st; lo=np.full(len(st),-np.inf); hi=-lo
    if free: lo[6],hi[6]=.6/.15,2./.15
    o=least_squares(lambda p:res(p*st),p0,diff_step=.08 if not free else [.08]*6+[.05],bounds=(lo,hi),max_nfev=14); C=np.linalg.pinv(o.jac.T@o.jac)*np.outer(st,st); q=o.x*st; r=o.fun; n=0; ch={}
    for a in arms: m=L[a][0].sum(); ch[a]=(r[n:n+m]**2).sum(); n+=m
    if rate is not None: ch['rate']=(r[n:]**2).sum()
    J=np.array([[-1,0,0,0,1,0]+[0]*free,[0,-1,0,0,0,1]+[0]*free]); d=J@q; e=np.sqrt(np.diag(J@C@J.T)); return dict(chi2=2*o.cost,ndf=len(r)-len(st),dx=d[0],dz=d[1],e_dx=e[0],e_dz=e[1],wid=q[6] if free else wid,e_wid=C[6,6]**.5 if free else 0,x_c=q[0],z_c=q[1],ax=q[2],az=q[3],**{'chi2_'+k:v for k,v in ch.items()}),q
def pseudo(src,files,place,wid=1.,seed=71,extra=X):
    M=Model('ACDB',src,1,seed,files=files,extra=extra,wid=wid,ref=C0 if src=='p10' else REF6); q=(C0['x'],C0['z'],C0['ax'],C0['az'],C0['x']+place[0],C0['z']+place[1]); return {a:M.curve(a,q) for a in 'ACDB'}
def show2(n,z): print(f"{n:52s} chi2 {z['chi2']:5.1f}/{z['ndf']} offset ({z['dx']:.1f}+-{z['e_dx']:.1f}, {z['dz']:.1f}+-{z['e_dz']:.1f}) width {z['wid']:.2f}+-{z['e_wid']:.2f} capsule ({z['x_c']:.1f},{z['z_c']:.1f},{z['ax']:.3f},{z['az']:.3f})",flush=True); return dict(name=n,**z)
