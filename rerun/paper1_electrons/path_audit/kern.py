"""linear response of the wft forward fit (chamber A bundle, free charge per 60 ns bin, 8 ADC noise) to a sideways shift of the charge of each depth bin.
dw = sum g_k dx_k from the variable-projection Jacobian; no digitisation, no diffusion statistics."""
import numpy as np,sys,os
sys.dont_write_bytecode=True; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import wft.model as wm; from wft.calib import CalibrationBundle
O=os.path.dirname(os.path.abspath(__file__)); D='/media/ucla/work/claude-jobs/17c92c46-displays/Analysis_pass1/mx17_det3_saturday_scan_6-27-26/long_run_resist_490V_drift_1000V/mx17_3/wft/calib_bundle'
cal=CalibrationBundle.load(D if os.path.isdir(D) else D+'/bundle.json'); wm.use_calibration(cal); hy=cal.hyper; V=cal.v_drift/1000; NOISE=8.; QMU=12000.
print('K',wm.K,'NSAMP',wm.NSAMP,'v',V)
zg=np.linspace(0,30,61); s68=lambda a:np.quantile(abs(a-np.nanmedian(a)),.68)
nb=int(np.ceil(30/(V*60))); depth=wm.UK[:nb]*V   # distance from the mesh
def kern(plane,q,p0,tan,prior=None):
    """q (K,) ; returns g_w (K,), g_p, and the residual operator pieces"""
    pos=np.arange(-14,15)*wm.PITCH; th=(p0,tan*V,300.); 
    J=wm._dmq(plane,pos,th,hy,q)/NOISE; M=wm.build_matrix(plane,pos,*th,hy)/NOISE
    F=q>0; Qf,_=np.linalg.qr(M[:,F]); P=lambda A:A-Qf@(Qf.T@A)
    Dk=np.stack([wm._rc_dmq(plane,pos,*th,hy,np.where(np.arange(wm.K)==k,q,0))[:,0] for k in range(nb)],1)/NOISE
    Jp=P(J); H=Jp.T@Jp
    if prior: H[2,2]+=1/prior**2
    G=np.linalg.solve(H,Jp.T@Dk); return G,np.linalg.inv(H),P(Dk),Jp
def prof(): q=np.zeros(wm.K); q[:nb]=QMU/nb; q[nb-1]*=30/(V*60)-(nb-1); return q
print('flat charge: response of the angle g_k [per mm, x 1000], bins from the mesh; uniform least squares for comparison')
d=depth-depth.mean(); u=d/(d@d)
for pl in 'xy':
    for tan in (0.,.1,.3):
        g=np.mean([kern(pl,prof(),p,tan)[0][1]/V for p in np.arange(8)/8*wm.PITCH],0); sg=np.mean([kern(pl,prof(),p,tan)[1][1,1]**.5/V for p in np.arange(8)/8*wm.PITCH]); print(pl,tan,'sum %.4f sum*d %.3f'%(g.sum(),g@depth),(1e3*g).round(1),'noise only %.3f deg'%np.degrees(sg))
print('uniform',(1e3*u).round(1))
rng=np.random.default_rng(3); N=int(sys.argv[1]) if len(sys.argv)>1 else 3000
kb=np.clip(((30-zg)/(V*60)).astype(int),0,nb-1); cnt=np.bincount(kb,minlength=nb)
print('per event: real deposits per bin (Q from Geant4, median scaled to 12000 ADC for 4 GeV muons); s68 in deg of: U = uniform chord - entry, F = detector fit - entry (path only), F-U; T = incl. delta rays, T-chord; chi2 = extra chi2 of the bend, median and 90 %')
for tag,t0 in (('mu4',0),('e2',0),('e3',0),('e4',0),('e6',0),('e8',0),('e12',0),('e16',0),('mu4t',.3),('e3t',.3),('e8t',.3)):
    z=np.load(f'{O}/out/{tag}.npz'); X=z['X'].astype(float); ok=np.flatnonzero(np.isfinite(X[:,0]))[:N]; r=[]
    X=X[ok]-t0*zg; Q=z['Q'][ok][:,::-1].astype(float); C=z['C'][ok][:,::-1].astype(float)   # 14 bins from the mesh
    zc=zg-15; U=-(X@zc)/(zc@zc)
    for i in range(len(ok)):
        q=np.zeros(wm.K); q[:nb]=np.maximum(Q[i],.02)*QMU/6.33; x=np.bincount(kb,X[i],nb)/cnt; c=C[i]/np.maximum(Q[i],.02)
        G,Hi,R,Jp=kern('x' if i%2 else 'y',q,rng.uniform(0,wm.PITCH),-t0+rng.uniform(-.05,.05)); g=G[1]/V
        res=R@x-Jp@(G@x); rc=R@(x+c)-Jp@(G@(x+c)); r.append((g@x,g@(x+c),Hi[1,1]**.5/V,res@res,rc@rc,q.sum()))
    r=np.array(r); dg=lambda a:np.degrees(np.arctan(a)); f=s68; F,T=dg(r[:,0]),dg(r[:,1]); U=dg(U)
    print(f'{tag:5s} n {len(r)} U {f(U):.2f} F {f(F):.2f} F-U {f(F-U):.3f} (rms<98% {np.std((F-U)[abs(F-U)<np.quantile(abs(F-U),.98)]):.3f}, >.7deg {100*np.mean(abs(F-U)>.7):.2f}%, >2deg {100*np.mean(abs(F-U)>2):.2f}%) corr(F-U,U) {np.corrcoef(np.clip(F-U,-3,3),np.clip(U,-5,5))[0,1]:.2f} | T-U {f(T-U):.3f}, >2deg {100*np.mean(abs(T-U)>2):.1f}% | noise {np.degrees(np.median(r[:,2])):.3f} | chi2 bend med {np.median(r[:,3]):.0f} q90 {np.quantile(r[:,3],.9):.0f}; with delta med {np.median(r[:,4]):.0f}',flush=True)
