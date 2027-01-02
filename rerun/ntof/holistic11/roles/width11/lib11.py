"""lib11.py -- own reader, detector model and width fit. Horizontal view. s = miss distance perpendicular to the track, at a plane L from the strips"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,glob
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
from scipy.special import erf
import scint_cal as sc, geo
W='/media/ucla/work/ntof_pass2/'; ME=W+'holistic11/width11/'
CODE=dict(A=2,C=3,D=0); D0=dict(A=239.6,C=239.6,D=239.1); LC=dict(A=239.6+9.51,C=239.6-9.51,D=239.1+14.78); TB=np.array([0,.1,.2,.3,.51])
def r68(x,w=None):
    x=np.asarray(x,float)
    if w is None: return (np.quantile(x,.84)-np.quantile(x,.16))/2
    o=np.argsort(x); c=np.cumsum(np.asarray(w)[o]); q=np.interp([.16,.84],(c-.5*np.asarray(w)[o])/c[-1],x[o]); return (q[1]-q[0])/2
def energy(mv,bar,a): return np.where(bar==1,sc.plastic_MeV(mv,a+'1',period='prod')[0],sc.plastic_MeV(mv,a+'2',period='prod')[0])
def data(a,lo=25e6,hi=80e6,f='el.parquet'):
    d=pd.read_parquet(ME+f,filters=[('arm','==',a),('t_since_flash_ns','>',lo),('t_since_flash_ns','<',hi)]); p=d.pred_plastic.astype(str); d=d[p.isin(['L','R'])].copy(); d['bar']=np.where(d.pred_plastic.astype(str)=='L',1,2); d['E']=energy(d.plastic_mv_this_arm.to_numpy(float),d.bar.to_numpy(),a)
    return pd.DataFrame(dict(x=d.x_local,y=d.y_local,tx=d.tanx,ty=d.tany,E=d.E,bar=d.bar,t=d.t_since_flash_ns/1e6,rn=d.rn,cens=(d.x_cens_frac.fillna(0)>0)|(d.x_n_flagged.fillna(0)>0),q=d.q_per_len)).dropna(subset=['x','tx','ty','E']).astype({'x':float,'tx':float,'y':float,'ty':float})
def clean(x,y,a):
    k=(np.abs(x)<95)&(y>-125)&(y<60)
    if a=='C': k&=~((x>0)&(x<50))
    if a=='D': k&=~((x>-5)&(x<60))
    return k
# ---- detector: muons of the data (own pairs), digitised muons, digitised electrons
ZM=239.6-14.5
def muons():
    d=pd.read_parquet(ME+'mu.parquet'); d['subrun']=d.subrun.astype(str); d['arm']=d.arm.astype(str); sx=d.d_x/d.d_z; sy=d.d_y/d.d_z; z=np.where(d.arm=='A',ZM,-ZM); d=d.assign(sx=sx,sy=sy,xm=d.p0_x+sx*(z-d.p0_z),ym=d.p0_y+sy*(z-d.p0_z)); k=['rn','subrun','event_id']; p=d[d.arm=='A'].merge(d[d.arm=='C'],on=k,suffixes=('A','C')); lx,ly=(p.xmA-p.xmC)/2/ZM,(p.ymA-p.ymC)/2/ZM
    for a in 'AC': p['rx'+a]=1e3*(p['sx'+a]-lx); p['ry'+a]=1e3*(p['sy'+a]-ly)
    return p
def mucls(p,a):
    c='C' if a=='A' else 'A'; w=p[(p['rx'+c].abs()<50)&(p['ry'+c].abs()<50)&(p['ry'+a].abs()<60)&(p['rx'+a].abs()<80)]; return pd.DataFrame(dict(tx=w['tanx'+a].abs(),x=w['x_local'+a],y=w['y_local'+a],r=w['rx'+a]-w['rx'+a].median()))
def gcore(r,H=80.):
    r=np.asarray(r,float); r=r[abs(r)<H]
    def f(p): s=np.exp(p[1]); b=1/(1+np.exp(-p[2])); return -np.log((1-b)*np.exp(-.5*((r-p[0])/s)**2)/s/2.5066+b/2/H).sum()
    q=minimize(f,[0,np.log(r68(r)),-3],method='Nelder-Mead').x; return float(np.exp(q[1]))
_D={}
def det():
    if _D: return _D
    P=muons(); _D['mu']=P
    for a in 'AC':
        m=mucls(P,a); _D['M'+a]=np.array([gcore(m.r[(m.tx>=l)&(m.tx<h)]) for l,h in zip(TB[:-1],TB[1:])])
        g=pd.read_parquet(W+f'g4_sim/muons_{a}_pass2.parquet'); g=g[g.x_ok&g.x_quality_ok&(g.tan_u.abs()<.5)&(g.tan_v.abs()<.5)]; sg=np.sign(np.corrcoef(g.x_tan_theta,g.tan_u)[0,1]); r=1e3*(sg*g.x_tan_theta-g.tan_u); k=r.abs()<60; _D['S'+a]=np.array([r68(r[k&(g.tan_u.abs()>=l)&(g.tan_u.abs()<h)]) for l,h in zip(TB[:-1],TB[1:])])
    for q in 'MS': _D[q+'D']=np.sqrt((_D[q+'A']**2+_D[q+'C']**2)/2)
    e=pd.read_parquet(W+'holistic8/refpoint/ej.parquet'); _D['ej']=e[(e.str_=='lone')&(e.mr.abs()<60)]; return _D
def tracks(files):
    L=[]
    for i,f in enumerate(files):
        t=pd.read_parquet(f+'_tracks.parquet'); t=t[t.full&(t.particle=='e-')&(t.op=='RadioactiveDecay')&t.arm.isin([0,2,3])&(t.tu.abs()<.7)&(t.tv.abs()<.7)]; A=pd.read_parquet(f+'_arms.parquet',columns=['event','arm','pL','pR','g0','g1','g2','g3']); t=t.merge(A,on=['event','arm']); e=pd.read_parquet(f+'_events.parquet',columns=['event','x','y','z']).rename(columns=dict(x='bx',y='by',z='bz')); t=t.merge(e,on='event'); t['id']=t.event.astype(int)+i*10_000_000; L.append(t[['id','arm','u','v','w','ke','tu','tv','pL','pR','g0','g1','g2','g3','bx','by','bz']])
    return pd.concat(L,ignore_index=True)
def model(t,a,rng,rep=3,det_='full',L=None):
    """triggered, smeared tracks. out: x,y,tx (true tan of the entry line), s0 = perpendicular miss of the true line at plane L, e = its detector error (mm, perpendicular), pb, E, births from the capsule axis centre"""
    D=det(); q=t[t.arm==CODE[a]]; q=pd.concat([q]*rep,ignore_index=True); g=lambda c:q[c].to_numpy(float); L=L or D0[a]; w0=L-35.1; T=g('ke'); pb=((T+.511)**2-.511**2)/(T+.511); tu=g('tu'); i=np.clip(np.digitize(abs(tu),TB)-1,0,3); c=1/np.sqrt(1+tu**2); z=rng.normal(size=(2,len(q))); lev=(L-14.5)/1e3; gas=17.3/pb*(L-14.5)/225.1
    if det_=='gas': e=gas*z[0]
    elif det_=='none': e=0*z[0]
    elif det_=='point': e=gas*z[0]+lev*D['M'+a][i]*z[1]
    else:
        ej=D['ej']; ej=ej if a=='D' else ej[ej.arm_==a]; e=np.zeros(len(q))
        for k in range(4):
            p=ej[(ej.tan_u.abs()>=TB[k])&(ej.tan_u.abs()<TB[k+1])].sort_values('ke'); m=p.mr.to_numpy()-p.mr.median(); j=np.flatnonzero(i==k); n=(np.searchsorted(p.ke.to_numpy(),T[j])+rng.integers(-40,41,len(j))).clip(0,len(p)-1); e[j]=m[n]*(L-14.5)/225.1
        e=e+lev*np.sqrt(np.maximum(D['M'+a]**2-D['S'+a]**2,0))[i]*z[1]+np.sqrt(np.maximum(17.3**2*(1/pb**2-1/4.8**2),0))*z[0]
    ok,p,_=sc.triggers(np.c_[g('pL'),g('pR')],np.c_[g('g0'),g('g1'),g('g2'),g('g3')],a,rng,period='prod'); bar=np.where(p[:,0]>=p[:,1],1,2)
    o=pd.DataFrame(dict(id=q.id,x=g('u')+tu*(35.1-g('w')),y=g('v')+g('tv')*(35.1-g('w')),tx=tu,ty=g('tv'),s0=(g('u')-tu*(g('w')+w0))*c,e=e*c,pb=pb,ke=T,E=energy(p.max(1),bar,a),bar=bar,bx=g('bx')-geo.C0[0],by=g('by')-geo.C0[1],bz=g('bz')-geo.C0[2])); return o[ok&(abs(o.tx)<.5)&(abs(o.ty)<.5)].reset_index(drop=True)
# ---- fit: data histogram = simulation (x) Gaussian(sig) shifted + flat
H=90; ED=np.arange(-H,H+.1,2.); FX=np.arange(-170,170.1,1.); FC=(FX[1:]+FX[:-1])/2
def smear(F,n,V,sh):
    """histogram (1 mm bins FX, Fourier transform F) widened by V mm2 and shifted by sh -> content of the 2 mm bins ED. V < 0 takes width out; the gain is frozen above k = .5 / mm"""
    k=2*np.pi*np.fft.rfftfreq(n); c=np.r_[0,np.cumsum(np.fft.irfft(F*np.exp(-.5*V*(np.minimum(k,.5)**2 if V<0 else k**2)),n))]; return np.diff(np.interp(ED-sh,FX,c))
def med(s,w=None):
    m=np.median(s)
    for _ in range(3): k=abs(s-m)<60; m=np.median(s[k])
    return m
def fitw(d,s,w=None,V0=(4.,30.)):
    """returns V = missing variance (can be negative: then the simulation is too wide, done by fitting on a simulation smoothed by 6 mm2 less), bg share, shift, chi2, ndf, err of V from the data"""
    d=d-med(d); n=np.histogram(d,ED)[0].astype(float); s=s-med(s); h=np.histogram(s,FX,weights=w)[0]; h=h/h.sum(); N=n.sum()
    F=np.fft.rfft(h)
    def pdf(p):
        m=smear(F,len(h),p[0],p[1]); b=1/(1+np.exp(-p[2])); m=np.maximum(m,1e-9); return (1-b)*m/m.sum()+b/len(m)
    g=lambda p:-(n*np.log(np.maximum(pdf(p),1e-12))).sum()
    r=min((minimize(g,[v,0.,-3.5],method='Nelder-Mead',options=dict(xatol=2e-3,fatol=.01,maxiter=500)) for v in V0),key=lambda r:r.fun); V=r.x[0]; k=pdf(r.x)*N; dv=1.5; c=(g([V+dv,*r.x[1:]])+g([V-dv,*r.x[1:]])-2*r.fun)/dv**2; return dict(V=V,bg=1/(1+np.exp(-r.x[2])),sh=r.x[1],chi2=((n-k)**2/np.maximum(k,1)).sum(),ndf=len(n)-4,eV=1/np.sqrt(max(c,1e-9)),N=N)
def ew(d,q,w,eb=np.arange(3,9.1,.5)):
    """weights that give the simulation the plastic spectrum of the data"""
    i=np.clip(np.digitize(q,eb)-1,0,len(eb)-2); return w*(np.histogram(d,eb)[0]/np.maximum(np.histogram(q,eb,weights=w)[0],1e-9))[i]
def boot(d,s,w,ids,rng,n=10):
    u=pd.factorize(ids)[0]; return np.std([fitb(d,s,w*rng.poisson(1,u.max()+1)[u],ids)['V'] for _ in range(n)])
def fitb_old(d,s,w,ids,V0=10.,full=False):
    """as fitw, but the statistics of the simulation enter the error of each bin (decays used several times are counted once): chi2 = sum (n-k)^2/(n + var_sim). The variance of the simulation is taken after the widening"""
    d=d-med(d); n=np.histogram(d,ED)[0].astype(float); s=s-med(s); h=np.histogram(s,FX,weights=w)[0]; S=h.sum(); h=h/S; N=n.sum(); rep=len(s)/max(len(np.unique(ids)),1); h2=np.histogram(s,FX,weights=w**2)[0]/S**2*rep; F=np.fft.rfft(h); F2=np.fft.rfft(h2)
    xc=(ED[1:]+ED[:-1])/2; B=np.ones(len(xc))/len(xc)
    def mod(V,sh):
        m=smear(F,len(h),V,sh); sg2=max(V,0.); v=np.maximum(smear(F2,len(h),sg2/2,sh),0)
        v=v/np.sqrt(1+np.pi*sg2)      # averaging over neighbouring bins of 2 mm
        return m,v
    def chi(p,out=False):
        if abs(p[1])>20 or not -40<p[0]<400: return 1e12
        m,v=mod(p[0],p[1]); b=1/(1+np.exp(-p[2])); k=N*((1-b)*m/m.sum()+b*B); e2=np.maximum(k,1)+(N*(1-b)/m.sum())**2*v; c=((n-k)**2/e2).sum(); return (c,k,e2) if out else c+np.log(e2).sum()
    r=minimize(chi,[V0,.0,-3.5],method='Nelder-Mead',options=dict(initial_simplex=[[V0,0,-3.5],[V0+6,0,-3.5],[V0,1.,-3.5],[V0,0,-3.]],xatol=5e-3,fatol=5e-3,maxiter=800)); V,sh,lb=r.x; c,k,e2=chi(r.x,True); dv=3.
    pr=lambda v:minimize(lambda q:chi([v,q[0],q[1]]),[sh,lb],method='Nelder-Mead',options=dict(initial_simplex=[[sh,lb],[sh+.3,lb],[sh,lb+.2]],xatol=5e-3,fatol=5e-3)).fun; cur=(pr(V+dv)+pr(V-dv)-2*r.fun)/dv**2; o=dict(V=V,eV=(2/max(cur,1e-6))**.5,bg=1/(1+np.exp(-lb)),sh=sh,chi2=c,ndf=len(n)-4,N=N)
    if full: o.update(n=n,k=k,e2=e2)
    return o

# ---- MAIN FIT (closure cl3.py). One smooth true shape T (cubic splines, knots KN mm) is fitted at the same time to the simulation (h = T, covariance decay by decay) and to the data (d = A G(V) T + flat, shifted).
# The errors do not depend on V. Earlier versions compared d with the widened noisy template: widening also smooths the noise of the template, which the ln(det) term rewards -> V too large by 2-15 mm2 (cl2, cl3).
import scipy.sparse as sp
from scipy.interpolate import BSpline
VG=np.arange(-14,91,2.); _G={}; KN=6.; _t=np.arange(-132-3*KN,132+3*KN+.1,KN); _B=np.stack([np.nan_to_num(BSpline.basis_element(_t[i:i+5],extrapolate=False)(FC)) for i in range(len(_t)-4)],1); HE=np.arange(-120,121,2.); _R=np.array([(FC>a)&(FC<a+2) for a in HE[:-1]],float)
def _gain(V):
    if V not in _G:
        I=np.eye(len(FC)); _G[V]=np.array([smear(np.fft.rfft(I[i]),len(FC),V,0.) for i in range(len(FC))]).T
    return _G[V]
def smoothcov(C,sig=3.,lag=20):
    """covariance of the template, smoothed along its diagonals (2 mm bins): an empty bin of a small sample has an uncertainty too"""
    n=len(C); O=np.zeros_like(C)
    for l in range(lag+1):
        x=gaussian_filter1d(np.diagonal(C,l).copy(),sig,mode='nearest'); i=np.arange(n-l); O[i,i+l]=x; O[i+l,i]=x
    return O
def fitb(d,s,w,ids,V0=None,full=False,vg=VG):
    d=np.asarray(d,float); s=np.asarray(s,float); d=d-med(d); n=np.histogram(d,ED)[0].astype(float); s=s-med(s); N=n.sum(); k=(s>HE[0])&(s<HE[-1]); u=pd.factorize(np.asarray(ids)[k])[0]; M=sp.csr_matrix((np.asarray(w,float)[k],(u,((s[k]-HE[0])/2).astype(int).clip(0,len(HE)-2))),shape=(u.max()+1,len(HE)-1)); h=np.asarray(M.sum(0)).ravel(); S=h.sum(); h=h/S
    C=smoothcov((M.T@M).toarray())/S**2; C=C+np.eye(len(C))*max(np.trace(C)/len(C)*1e-3,1e-12); ev,U=np.linalg.eigh(C); ev=np.maximum(ev,ev.max()*1e-5); Wh=(U/np.sqrt(ev)).T; XH=Wh@(_R@_B); yh=Wh@h
    nb=_B.shape[1]; sd=np.sqrt(np.maximum(gaussian_filter1d(n,1.),1)); c0=np.linalg.lstsq(XH,yh,rcond=None)[0]
    def at(V):
        GB=_gain(V)@_B; c=c0; A=N*.95; sh=0.
        for it in range(4):
            m=GB@c; m=np.interp((ED[1:]+ED[:-1])/2-sh,(ED[1:]+ED[:-1])/2,m); Gs=GB if abs(sh)<1e-9 else np.array([np.interp((ED[1:]+ED[:-1])/2-sh,(ED[1:]+ED[:-1])/2,GB[:,j]) for j in range(nb)]).T
            X=np.zeros((len(n)+len(yh),nb+3)); X[:len(n),:nb]=A*Gs/sd[:,None]; X[:len(n),nb]=N*m/sd; X[:len(n),nb+1]=N/len(n)/sd; X[:len(n),nb+2]=-A*np.gradient(m,2.)/sd; X[len(n):,:nb]=XH
            y=np.r_[n/sd,yh]; p=np.linalg.lstsq(X,y,rcond=1e-10)[0]; c=p[:nb]; A+=p[nb]*N; sh=float(np.clip(sh+p[nb+2],-20,20))
        r=y-X@p; return (r**2).sum(),p[nb+1],sh,(X@p)[:len(n)]*sd,(r[:len(n)]**2).sum()
    T=[at(V) for V in vg]; f=np.array([t[0] for t in T]); i=int(f.argmin()); t=T[i]; V=vg[i]; j=np.arange(max(0,i-4),min(len(vg),i+5)); q=np.polyfit(vg[j]-vg[i],f[j],3 if len(j)>5 else 2)
    if 0<i<len(vg)-1: g=np.linspace(-4,4,161); V=vg[i]+g[np.polyval(q,g).argmin()]
    cur=np.polyfit(vg[j]-vg[i],f[j],2)[0]; o=dict(V=V,eV=cur**-.5 if cur>0 else 30.,bg=t[1],sh=t[2],chi2=t[0],ndf=len(n)+len(h)-nb-4,chi2d=t[4],N=N)
    if full: o.update(n=n,k=t[3],e2=sd**2,prof=f)
    return o
