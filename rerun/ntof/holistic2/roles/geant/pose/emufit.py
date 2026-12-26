"""emufit.py -- the pose fit with the smooth model of emu.py: closure at true places (pseudo-data from files that the model did not use) and the data. Free: x_c, z_c, ax, az, dx, dz, beam width. Six starts each, best chi2. Same errors as ref_yield/posefit.cov. -> emufit_closure.csv, emufit_data.csv"""
import sys,pickle; from emu import *; ST=[(-14,-7,-.05,.1,8.5,3),(-16,-9,-.01,.13,13,8),(-15,-8,-.02,.11,6,0),(-13,-9,0.,.09,11,5)]
def fitE(Z,data,wid=None,arms='ACDB',rate=None,sysf=1.,prior=None):
    K,S,E=Z['K'],Z['S'],Z['E']; L={}
    for a in arms: j='ACDB'.index(a); e2=data[a][:,1]**2+E[j]**2+S[j]**2; k=np.isfinite(e2)&(HH<20); V=np.diag(np.where(k,e2,1.))+sysf**2*(cov(np.zeros(11),a)); L[a]=(j,k,np.linalg.inv(np.linalg.cholesky(V[np.ix_(k,k)])))
    f=lambda u:u if wid is None else np.r_[u,wid]
    def res(u):
        q=f(u*s0); b=basis(q)[0]; r=[W@((K[j]@b)-data[a][:,0])[k] for a,(j,k,W) in L.items()]
        if rate is not None: rate.wid=q[6]; r.append(rate((q[0],q[1],q[2],q[3],q[0]+q[4],q[1]+q[5])))
        if prior is not None and wid is None: r.append([(q[6]-1)/prior])
        return np.concatenate(r)
    n=6 if wid is not None else 7; s0=np.array([1,1,.03,.03,1.5,1.5,.15])[:n]; best=None
    for st in ST:
        p=np.r_[st,1.][:n]/s0; o=least_squares(res,p,bounds=(LO[:n]/s0,HI[:n]/s0),diff_step=1e-3 if rate is None else .02); best=o if best is None or o.cost<best.cost else best
    o=best; C=np.linalg.pinv(o.jac.T@o.jac)*np.outer(s0,s0); q=o.x*s0; e=np.sqrt(np.diag(C)); return dict(chi2=2*o.cost,ndf=len(o.fun)-n,dx=q[4],e_dx=e[4],dz=q[5],e_dz=e[5],wid=q[6] if wid is None else wid,e_wid=e[6] if wid is None else 0,x_c=q[0],z_c=q[1],ax=q[2],az=q[3])
def line(n,z): print(f"{n:56s} chi2 {z['chi2']:5.1f}/{z['ndf']} offset ({z['dx']:5.1f}+-{z['e_dx']:.1f}, {z['dz']:5.1f}+-{z['e_dz']:.1f}) width {z['wid']:.2f}+-{z['e_wid']:.2f} capsule ({z['x_c']:.1f}, {z['z_c']:.1f}, {z['ax']:.3f}, {z['az']:.3f})",flush=True)
if __name__=='__main__':
    Z=dict(np.load('cache/emu_half.npz')); O=[]; F=[range(i,i+3) for i in (18,21,24,27)]
    for J,src,fl,wds in (((10.9,7.),'p10',F,(1.,1.2)),((10.,4.5),'p10',F,(1.,)),((12.,6.),'p10',F[::2],(1.,)),((6.,0.),'p6',[range(0,4),range(4,8)],(1.,))):
        for w in wds:
            for i,s in enumerate(fl):
                d=pseudo(src,s,J,w,171+i)
                for n,wf in (('free',None),('fixed 1',1.)): z=fitE(Z,d,wf); O.append(dict(true_dx=J[0],true_dz=J[1],true_wid=w,set=i,fit=n,src=src,**z)); line(f'true {J} width {w} set {i}, width {n}',z)
    O=pd.DataFrame(O); O.to_csv('emufit_closure.csv',index=False); O['b_dx']=O.dx-O.true_dx; O['b_dz']=O.dz-O.true_dz; g=O.groupby(['true_dx','true_dz','true_wid','fit']); print(pd.DataFrame(dict(n=g.size(),bias_dx=g.b_dx.mean(),err=g.b_dx.std()/g.size()**.5,scatter=g.b_dx.std(),bias_dz=g.b_dz.mean(),err_z=g.b_dz.std()/g.size()**.5,wid=g.wid.mean(),swid=g.wid.std(),chi2=g.chi2.mean())).round(2).to_string())
