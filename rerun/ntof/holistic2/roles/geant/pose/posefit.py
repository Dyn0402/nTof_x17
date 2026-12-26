"""posefit.py -- pose of the capsule and of the fast beam from late tracks, with a Geant4 sample made in the POSED capsule (geant b12test, 6e6 decays at capsule (-15.2,-35,-8.1), slopes (-.020,.111), pipe axis (-5.2,-3.6)).
Every simulated track keeps its own birth point in the wrap, so scattering and the side-dependent absorption are Geant4's. A new pose moves the capsule rigidly by a few mm; a new beam place is a weight dens(new)/dens(old).
Estimator = the band crossing per 10 mm of height, same code for data and model (weighted version of capsule_tof.crossing).  Library; see posefit_run.py."""
import numpy as np,pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm
from sept26_prelim_analysis import capsule_b12_fit as F,capsule_b12 as B,capsule_pose as P,capsule_profile as Q
from ntof_tracking.reco import geometry as GEO
ID={'D':0,'B':1,'A':2,'C':3}; FOOT=dict(A=16.35,C=17.3,D=15.5,B=15.75); UW={**F.FR,'B':(np.array([0,0,1]),np.array([-1,0,0]),1)}; HH=np.arange(-80,21,10.); C0=dict(x=-15.2,y=-35.,z=-8.1,ax=-.020,az=.111,bx=-5.2,bz=-3.6); DP={a:GEO.STRIP_DIST[a] for a in 'ABCD'}; FBG=dict(A=.13,C=.21,D=.31,B=.2)
def wq(x,w):  # weighted median
    o=np.argsort(x); c=np.cumsum(w[o]); return x[o][np.searchsorted(c,.5*c[-1])]
def lin(x,y,w): W=w.sum(); mx,my=(w*x).sum()/W,(w*y).sum()/W; a=(w*(x-mx)*(y-my)).sum()/(w*(x-mx)**2).sum(); return a,my-a*mx,mx,(w*(x-mx)**2).sum()/W
def crossing(pos,disp,w,window=100.):
    def fit(sel):
        k=sel.copy()
        for _ in range(4): a,b,_,_=lin(pos[k],disp[k],w[k]); r=disp-(a*pos+b); s=1.4826*wq(abs(r[k]),w[k]); k=sel&(abs(r)<3*s)
        a,b,mx,vx=lin(pos[k],disp[k],w[k]); x0=-b/a; r=disp[k]-(a*pos[k]+b); sg=((w[k]*r*r).sum()/w[k].sum())**.5; ne=w[k].sum()**2/(w[k]**2).sum(); return x0,sg/abs(a)/ne**.5*(1+(x0-mx)**2/max(vx,1e-9))**.5
    x=fit(np.ones(len(pos),bool))
    for _ in range(2): x=fit(abs(pos-x[0])<window)
    return x
def curve(pos,disp,hgt,w=None):
    w=np.ones(len(pos)) if w is None else w; o=[]
    for h in HH: k=(hgt>=h)&(hgt<h+10)&(w>0); o.append(crossing(pos[k],disp[k],w[k]) if k.sum()>200 else (np.nan,np.nan))
    return np.array(o)
def sim(n,a,seed=0,copies=1,trig=(.285,3.2),extra=0.,files=None):
    d=pd.read_parquet(f'cache/sim_{n}.parquet',filters=[('arm','==',ID[a])]+([('file','in',list(files))] if files else [])); d=d[(d.wall_max>=trig[0])&(d.plas_max>=trig[1])&(d.tu.abs()<.6)&(d.tv.abs()<.6)]; e=B.resid(a if a in 'AC' else 'A'); r=np.random.default_rng(100+seed); o=[]
    if isinstance(extra,dict): extra=extra[a]
    for _ in range(copies):
        i=r.integers(0,len(e),len(d)); z=d[['ox','oy','oz','pL','pR']].copy(); 
        for c,k in(('um','du'),('vm','dv'),('tu','dtu'),('tv','dtv')): z[c]=d[c].to_numpy()+e[k].to_numpy()[i]
        if extra: z['tu']+=r.normal(size=len(z))*extra/DP[a]; z['tv']+=r.normal(size=len(z))*extra/DP[a]
        o.append(z)
    return pd.concat(o,ignore_index=True)
def view(a,u,v,tu,tv): s=UW[a][2]; return s*(u-FOOT[a]),-s*tu*DP[a],v-tv*DP[a]
_bg={}
def bg(a,seed):
    if a not in _bg: d=pd.read_parquet(f'cache/r4_{a}.parquet',columns=['pos','disp','hgt']).sample(60000,random_state=1); _bg[a]=d
    d=_bg[a]; r=np.random.default_rng(seed); i=r.permutation(len(d)); return d.pos.to_numpy(),d.disp.to_numpy()[i],d.hgt.to_numpy()[i]
class Model:
    def __init__(s,arms='ACD',src='q10',copies=2,seed=0,trig=(.285,3.2),wid=1.,fbg=FBG,ref=C0,files=None,extra=0.):
        s.arms=arms; s.S={a:{c:v.to_numpy(float) for c,v in sim(src,a,seed,copies,trig,extra,files).items()} for a in arms}; s.w0={a:F.dens(d['ox']-ref['bx'],d['oz']-ref['bz']) for a,d in s.S.items()}; s.B={a:bg(a,seed+11) for a in arms}; s.wid=wid; s.f=fbg; s.ref=ref
    def dens(s,x,z):
        if s.wid==1: return F.dens(x,z)
        mx,mz=-3.18,.22; return F.dens((x-mx)/s.wid+mx,(z-mz)/s.wid+mz)/s.wid**2
    def curve(s,a,q):
        xc,zc,ax,az,bx,bz=q; d=s.S[a]; R=s.ref; t=d['oy']-R['y']; dx=(xc-R['x'])+(ax-R['ax'])*t; dz=(zc-R['z'])+(az-R['az'])*t; px=d['ox']-R['x']-R['ax']*t; pz=d['oz']-R['z']-R['az']*t; dy=-(ax-R['ax'])*px-(az-R['az'])*pz
        w=np.clip(s.dens(d['ox']+dx-bx,d['oz']+dz-bz)/np.maximum(s.w0[a],1e-12),0,8); U,O,_=UW[a]; du=U[0]*dx+U[2]*dz; dw=O[0]*dx+O[2]*dz; u=d['um']+du-d['tu']*dw; v=d['vm']+dy-d['tv']*dw; k=(abs(d['tu'])<.5)&(abs(d['tv'])<.5)&(abs(u)<P.HALF)&(abs(v)<P.HALF)
        p,e,h=view(a,u[k],v[k],d['tu'][k],d['tv'][k]); w=w[k]; b=s.B[a]; f=s.f[a]; wb=f/(1-f)*w.sum()/len(b[0]); return curve(np.r_[p,b[0]],np.r_[e,b[1]],np.r_[h,b[2]],np.r_[w,np.full(len(b[0]),wb)])
OFF=dict(A=.7,C=.7,D=.7,B=10.); SLP=.5; SB=.35     # systematic errors, mm: common shift of an arm, slope per 50 mm of height, single bin
def cov(e2,a): t=(HH+5+30)/50; return np.diag(e2+SB**2)+OFF[a]**2+SLP**2*np.outer(t,t)
def fit(M,data,start=(-14,-7,-.05,.1,-5.5,-4),arms=None,rate=None,free=6):
    arms=arms or M.arms; M0={a:M.curve(a,start) for a in arms}; L={}
    for a in arms: e2=data[a][:,1]**2+M0[a][:,1]**2; k=np.isfinite(e2)&(HH<20); L[a]=(k,np.linalg.inv(np.linalg.cholesky(cov(np.where(k,e2,1.),a)[np.ix_(k,k)])))
    def res(q):
        r=[L[a][1]@(M.curve(a,q)[:,0]-data[a][:,0])[L[a][0]] for a in arms]
        if rate is not None: r.append(rate(q))
        return np.nan_to_num(np.concatenate(r))
    st=np.array([1.,1.,.03,.03,1.5,1.5]); o=least_squares(lambda p:res(p*st),np.array(start)/st,diff_step=.08,x_scale=1.,max_nfev=14); C=np.linalg.pinv(o.jac.T@o.jac)*np.outer(st,st); q=o.x*st; r=o.fun; n=0; ch={}
    for a in arms: m=L[a][0].sum(); ch[a]=(r[n:n+m]**2).sum(); n+=m
    if rate is not None: ch['rate']=(r[n:]**2).sum()
    return q,C,2*o.cost,ch,len(r)-6
def show(n,z):
    q,C,c,ch,nd=z; e=np.sqrt(np.diag(C)); A=np.array([[-1,0,0,0,1,0],[0,-1,0,0,0,1]]); d=A@q; de=np.sqrt(np.diag(A@C@A.T)); print(f"{n:34s} chi2 {c:5.1f}/{nd} {dict((k,round(v,1)) for k,v in ch.items())} capsule x {q[0]:.1f}+-{e[0]:.1f} z {q[1]:.1f}+-{e[1]:.1f} ax {q[2]:.3f}+-{e[2]:.3f} az {q[3]:.3f}+-{e[3]:.3f} pipe axis {q[4]:.1f}+-{e[4]:.1f} {q[5]:.1f}+-{e[5]:.1f} OFFSET ({d[0]:.1f}+-{de[0]:.1f}, {d[1]:.1f}+-{de[1]:.1f})",flush=True)
    return dict(name=n,chi2=c,ndf=nd,dx=d[0],dz=d[1],e_dx=de[0],e_dz=de[1],x_c=q[0],z_c=q[1],ax=q[2],az=q[3],bx=q[4],bz=q[5],**{f'chi2_{k}':v for k,v in ch.items()})

class Rate:
    """decays above 3.3 MeV that each arm needs, from the measured rate per 7e12 p (yield arms2/poses: cosmics and an even outside field subtracted) over the acceptance of the weighted sample; the four must agree within 5 % (free common number)"""
    def __init__(s,sel='even',err=.05,E='3.3',ref=C0,wid=1.,drop=()):
        from ntof_calorimetry import scint_cal as S
        Y=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/yield/arms2_right_tables_new.csv'); Y=Y[(Y.bar=='arm')&(Y.sel==sel)&(Y.E.astype(str)==E)].set_index('arm').rate; O=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/yield/poses.csv'); O=O[(O.cfg=='q6')&(O.sel==sel)&(O.E.astype(str)==E)].set_index('arm').out
        V=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/geant/b12/b12_cfrp_ear2_pose1226.csv').iloc[:,1:].to_numpy(); s.V=V; s.T={}; s.err=err; s.ref=ref; s.wid=wid; s.wv0=F.dens(V[:,0]-ref['bx'],V[:,2]-ref['bz']); s.arms=[a for a in 'ABCD' if a not in drop]
        import glob; G='/media/ucla/work/ntof_pass2/holistic2/geant/sim/b12test/'; t=[]
        for f in sorted(glob.glob(G+'kt_*_arms.parquet')): a=pd.read_parquet(f,columns=['event','arm','pL','pR','g0','g1','g2','g3']); e=pd.read_parquet(f.replace('arms','events'),columns=['event','x','y','z']); t.append(a[(a[['pL','pR']].max(axis=1)>2.)].merge(e,on='event'))
        t=pd.concat(t)
        for a in 'ABCD':
            q=t[t.arm==ID[a]]; r=np.random.default_rng(3); p=np.stack([S.smear_mV(q[c].to_numpy(float),f'{a}{k+1}',r) for k,c in enumerate(('pL','pR'))],1); w=np.stack([S.smear_wall_mV(q[f'g{k}'].to_numpy(float),f'{a}{k+1}',r) for k in range(4)],1)
            c=np.array([max(float(S.plastic_mV(3.3 if E=='hw' else float(E),f'{a}{b}')) if E!='hw' else 0,S.edge(f'{a}{b}')) for b in(1,2)]); we=np.array([S.edge(f'W{a}{g}') for g in(1,2,3,4)])*(1. if E=='hw' else 1.15); k=(p>c).any(1)&(w>we).any(1); s.T[a]=q.loc[k,['x','y','z']].to_numpy(float)
        s.wt0={a:F.dens(v[:,0]-ref['bx'],v[:,2]-ref['bz']) for a,v in s.T.items()}; s.Y={a:Y[a]-O[a] for a in 'ABCD'}; s.nd=6e6; s.KAP=.0055
    def w(s,v,w0,q):
        xc,zc,ax,az,bx,bz=q; R=s.ref; t=v[:,1]-R['y']; x=v[:,0]+xc-R['x']+(ax-R['ax'])*t; z=v[:,2]+zc-R['z']+(az-R['az'])*t; mx,mz=-3.18,.22; return np.clip(F.dens((x-bx-mx)/s.wid+mx,(z-bz-mz)/s.wid+mz)/np.maximum(w0,1e-12),0,8)
    def N(s,q):
        T=s.w(s.V,s.wv0,q).mean()*s.nd; g=dict(A=q[1]-s.ref['z'],C=-(q[1]-s.ref['z']),D=q[0]-s.ref['x'],B=-(q[0]-s.ref['x'])); return {a:s.Y[a]/(s.w(s.T[a],s.wt0[a],q).sum()/T*(1+s.KAP*g[a])) for a in 'ABCD'}
    def __call__(s,q): n=s.N(q); l=np.log([n[a] for a in s.arms]); return (l-l.mean())/s.err
