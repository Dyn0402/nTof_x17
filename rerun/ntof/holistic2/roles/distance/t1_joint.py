"""Joint fit, one reference chamber R (A or C): opposite lines (R with C/A) and perpendicular lines (R with D, R with B).
Unknown: smooth angle response of R in both views (unmapped angles: t_meas = (1+s_p(x,y)) t + a_p(x,y)), and delta_D, delta_B, y offsets.
Opposite lines: t from strips / S. Changing S only rescales both views together (absorbed by s_x,s_y and the free path); the ratio is untouched.
Perpendicular lines: the direction has one free number (the path W along the normal is not used), so the residual is the component of the measured
direction across the line fixed by positions:  r = [ (ty-a_y)/(1+s_y) (L+d) - (tx-a_x)/(1+s_x) (dy-y0) ] / hypot(L,dy).
Regressors use position-based slopes (no noise bias)."""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/distance')
from t1lib import *
from scipy.interpolate import BSpline
from scipy.sparse import csr_matrix, vstack, hstack, diags
from scipy.sparse.linalg import spsolve
def bas(x,h,lo=-200,hi=200):
    n=int(round((hi-lo)/h)); t=lo+h*np.arange(-3,n+4); return BSpline.design_matrix(np.clip(x,lo,hi-1e-6),t,3).toarray()
def field(x,y,h): X,Y=bas(x,h),bas(y,h); return (X[:,:,None]*Y[:,None,:]).reshape(len(x),-1)
def reg(nb,lam,order=2):
    D2=np.diff(np.eye(nb),order,axis=0); I=np.eye(nb); return lam*np.vstack([np.kron(D2,I),np.kron(I,D2)])
PERP={'A':'DB','C':'DB','D':'AC'}
def getdata(R,sel,rng=None):
    u=G.U_HAT[R]; opp={'A':'C','C':'A','D':'B'}[R]
    e=pd.read_parquet(D+f'cache/ac_{R}_nomap.parquet'); e=e[(abs(e.ex)<.1)&(abs(e.ey)<.1)]
    P=[]
    for o in PERP[R]:
        q=load(R+o,nm='_nomap'); q=q[(q.a>.05)&(q.a<.95)&(abs(q.ry)<60)&(abs(q.rz)<80)&(abs(q.dy/q.L)<2)&(q.txt>sel['t0'])&(q.txt<sel['t1'])&(abs(q.xr)<sel['xm'])&(abs(q.yr)<178)&(abs(q.yo)<178)].copy(); q['o']=o
        # sign in R's local x: a = -(tx*s); position-based slope
        q['s']=np.sign(u@G.W_HAT[o]); P.append(q)
    return e,pd.concat(P)
def fit(R,sel,ha=40,hs=80,la=3.,ls=30.,common=False,rng=None,verbose=False,nit=8,dt=None):
    e,p=dt if dt is not None else getdata(R,sel)
    if rng is not None:                       # bootstrap over events
        e=e.iloc[rng.integers(0,len(e),len(e))]; p=p.iloc[rng.integers(0,len(p),len(p))]
    na=int(400/ha)+3; ns=int(400/hs)+3
    A1=field(e.x.values,e.y.values,ha); S1=field(e.x.values,e.y.values,hs); A2=field(p.xr.values,p.yr.values,ha); S2=field(p.xr.values,p.yr.values,hs)
    txm=p.tx.values*p.s.values; tym=p.ty.values                    # local slopes d/dw
    L,dy,s=p.L.values,p.dy.values,p.s.values; o1,o2=PERP[R]; isD=(p.o.values==o1).astype(float); isB=1-isD
    # position-based slope: calibrate a on txt (mean of measured a in bins of txt) to remove the bias of the steep position
    a_p=np.zeros(len(p))
    for o in PERP[R]:
        m=p.o.values==o; c=np.polyfit(p.txt.values[m],np.clip(p.a.values[m],0,1),2); a_p[m]=np.polyval(c,p.txt.values[m])
    tx_p=-a_p*s; ty_p=-a_p*dy/L
    N=np.hypot(L,dy); K=A1.shape[1]; M=S1.shape[1]
    Z=lambda n,m: np.zeros((n,m))
    n1,n2=len(e),len(p)
    # unknown vector: a_x[K], a_y[K], s_x[M], s_y[M] (or common + 1 const), dD,dB, yD,yB
    X,Yt=e.X.values,e.Y.values
    if common: Sx=lambda B,t:np.hstack([B*t[:,None],Z(len(t),1)]); Sy=lambda B,t:np.hstack([B*t[:,None],t[:,None]]); nsc=M+1
    else: Sx=lambda B,t:np.hstack([B*t[:,None],Z(len(t),M)]); Sy=lambda B,t:np.hstack([Z(len(t),M),B*t[:,None]]); nsc=2*M
    Rx=np.hstack([A1,Z(n1,K),Sx(S1,X),Z(n1,4)]); Ry=np.hstack([Z(n1,K),A1,Sy(S1,Yt),Z(n1,4)])
    bx,by=e.ex.values,e.ey.values
    # perpendicular: r0 = tym*L - txm*s*dy (local x slope toward O is s*tx) ; y local slope = d y/dw: same sign as global
    r0=(tym*L-txm*s*dy)/N
    # model expectation of r0:  a_y L/N - a_x s dy/N + s_y ty L/N - s_x tx s dy/N - ty_true*delta/N + ... : ty_true(L+d)=tx_true s (dy-y0)
    Rp=np.hstack([-A2*(s*dy/N)[:,None],A2*(L/N)[:,None],Sx(S2,tx_p)*(-s*dy/N)[:,None]+Sy(S2,ty_p)*(L/N)[:,None],
                  np.c_[-ty_p/N*isD,-ty_p/N*isB,-tx_p*s/N*isD,-tx_p*s/N*isB]])
    npar=Rp.shape[1]
    Pn=[]; r2=reg(na,la); Pn+= [np.hstack([r2,Z(len(r2),npar-K)]),np.hstack([Z(len(r2),K),r2,Z(len(r2),npar-2*K)])]
    r3=reg(ns,ls); nn=1 if common else 2
    for i in range(nn): Pn.append(np.hstack([Z(len(r3),2*K+i*M),r3,Z(len(r3),npar-2*K-(i+1)*M)]))
    Pn.append(np.diag(np.r_[np.full(2*K,.05),np.full(nsc,.05),np.zeros(4)]))
    Pn=np.vstack(Pn); HP=Pn.T@Pn
    w1x=np.ones(n1);w1y=np.ones(n1);w2=np.ones(n2); sx=sy=.017; sp=.02
    for it in range(nit):
        H=HP+(Rx*(w1x/sx**2)[:,None]).T@Rx+(Ry*(w1y/sy**2)[:,None]).T@Ry+(Rp*(w2/sp**2)[:,None]).T@Rp
        g=Rx.T@(w1x*bx)/sx**2+Ry.T@(w1y*by)/sy**2+Rp.T@(w2*r0)/sp**2
        q=np.linalg.solve(H+1e-9*np.eye(npar),g); ex,ey,ep=bx-Rx@q,by-Ry@q,r0-Rp@q
        mad=lambda v:1.4826*np.median(abs(v)); sx,sy=mad(ex),mad(ey); sp=mad(ep)
        T=lambda v,s:np.where(abs(v)<4.5*s,(1-(v/(4.5*s))**2)**2,0); w1x,w1y,w2=T(ex,sx),T(ey,sy),T(ep,sp)
    return dict(dD=q[-4],dB=q[-3],yD=q[-2],yB=q[-1],nD=int((w2*isD>0).sum()),nB=int((w2*isB>0).sum()),sx=sx,sy=sy,sp=sp),q
if __name__=='__main__':
    base=dict(t0=.1,t1=.5,xm=175)
    out=[]
    V=[('base',{},{}),('t<.4',dict(t1=.4),{}),('t<.6',dict(t1=.6),{}),('x<150,t<.6',dict(xm=150,t1=.6),{}),('ha20',{},dict(ha=20)),('hs40',{},dict(hs=40)),('hs200',{},dict(hs=200)),('ls3',{},dict(ls=3.)),('ls300',{},dict(ls=300.)),('la30',{},dict(la=30.)),('common',{},dict(common=True)),('common t<.6',dict(t1=.6),dict(common=True))]
    for R in 'AC':
        for nm,s,k in V:
            sel={**base,**s}; f,_=fit(R,sel,**k); out.append(dict(R=R,v=nm,**f)); print(R,f'{nm:12s}',{a:round(float(b),3) for a,b in f.items()},'sum',round(f['dD']+f['dB'],2),flush=True)
        dt=getdata(R,base); rng=np.random.default_rng(1); b=np.array([[f[k] for k in('dD','dB','yD','yB')] for f in (fit(R,base,rng=rng,dt=dt)[0] for _ in range(24))])
        print(R,'boot sd',b.std(0).round(2),'corr',np.round(np.corrcoef(b[:,0],b[:,1])[0,1],2),'sum sd',(b[:,0]+b[:,1]).std().round(2),flush=True); out.append(dict(R=R,v='boot_sd',dD=b[:,0].std(),dB=b[:,1].std()))
    pd.DataFrame(out).to_csv(D+'t1_joint.csv',index=False)
