import numpy as np,pandas as pd,json
from scipy.optimize import minimize
from flux import flux
sky=np.load('sky.npz'); D=479.2
DS=dict(sx=np.arange(-.495,.5,.01),sy=np.arange(.0025,.5,.005))
def acc():                                                 # y efficiency only matters for E/W; map from tag tracks with |sy|>.2, 20 mm
    M={}
    for p,xc in(('A',-16.35),('C',17.3)):
        a=pd.read_parquet(f'tp_{p}.parquet'); a=a[a.sy.abs()>.15]; b=np.arange(-200,201,20.); n=np.histogram2d(a.xp-xc,a.yp,[b,b])[0]; k=np.histogram2d(a.xp-xc,a.yp,[b,b],weights=a.ok)[0]; M[p]=(xc,np.where(n>8,k/np.maximum(n,1),0))
    g=np.arange(-245,246,10.); X,Y=np.meshgrid(g,g,indexing='ij')
    def e(p,x,y):
        xc,q=M[p]; i=np.floor((x-xc+200)/20).astype(int); j=np.floor((y+200)/20).astype(int); ok=(i>=0)&(i<20)&(j>=0)&(j<20); return np.where(ok,q[np.clip(i,0,19),np.clip(j,0,19)],0)
    out=np.zeros((2,len(DS['sx']),len(DS['sy'])))
    for s in(0,1):
        for i,a in enumerate(DS['sx']):
            for j,b in enumerate(DS['sy']):
                if j%4: continue
                bb=(b+.0075)*(1-2*s); out[s,i,j:j+4]=(e('A',X+D/2*a,Y+D/2*bb)*e('C',X-D/2*a,Y-D/2*bb)).sum()*100/(1+a*a+bb*bb)**2
    return out
try: ACC=np.load('acc.npy')
except Exception: ACC=acc(); np.save('acc.npy',ACC)
SX,SY=np.meshgrid(DS['sx'],DS['sy'],indexing='ij'); EL=np.degrees(np.arctan(SY/np.hypot(1,SX)))
EB=np.array([0,2,4,6,8,10,12,15,20,26.]); 
class Model:
    def __init__(s,F,e): s.F=F; s.e=e
    def I(s,az,el):
        i=np.mod(np.floor(az),360).astype(int); u=az-np.floor(az)-.5; j=(el-s.e[0])/.25; j=np.clip(j,0,len(s.e)-1.001); a=j.astype(int); v=j-a
        f=lambda k:(s.F[k%360,a]*(1-v)+s.F[k%360,a+1]*v); w=np.abs(u); return f(i)*(1-w)+f(i+np.sign(u).astype(int))*w
FE=None
def flat(h):                                               # flat skyline at height h (west only) and 2 deg east
    global FE
    az=sky['az']; X=np.where((sky['el'][None,:]<np.where(az<180,2.,h)[:,None]),1e7,0.)+sky['near']; return dict(az=az,el=sky['el'],X=X,near=sky['near'])
def pred(M,dh,f,rot,NX,mir=''):
    """W and E rates in bins (|sx| mirrored azimuth, el). NX: bins in sx."""
    d=dh/D; o=[]
    for s in(0,1):                                         # 0: sy>0, comes from A (east); 1: from C (west)
        sg=1-2*s; t=SY-sg*d; north=SX*sg; east=sg*np.ones_like(SX)      # measured minus offset
        az=np.degrees(np.arctan2(east,north)); 
        if mir=='EW': az=-az
        if mir=='UD': az=az+180
        if mir=='NS': az=180-az
        el=np.degrees(np.arctan(t/np.hypot(1,SX))); w=(M.I(az+rot,el)+f)*ACC[s]
        o.append(np.histogram2d(SX.ravel(),EL.ravel(),[NX,EB],weights=w.ravel())[0])
    return o
def counts(c,NX):
    return [np.histogram2d(q.sx,q.el,[NX,EB])[0] for q in(c[c.sy>0],c[c.sy<0])]
def nll(p,M,E,W,NX,rot=None,mir='',usef=True,usedh=True):
    dh=p[0] if usedh else 0.; f=abs(p[1]) if usef else 0.; r=p[2] if rot is None else rot
    a,b=pred(M,dh,f,r,NX,mir); q=np.clip(b/(a+b),1e-6,1-1e-6); n=E+W; k=n>0
    s=0.; 
    with np.errstate(divide='ignore',invalid='ignore'): s=np.where(W>0,W*np.log(W/n/q),0)+np.where(E>0,E*np.log(E/n/(1-q)),0)
    return 2*s[k].sum()
def best(M,E,W,NX,rot=1.1,**k):
    b=None
    for x0 in([0.,.1,1.1],[4.,.3,1.1]):
        r=minimize(nll,x0 if rot is None else x0[:2],args=(M,E,W,NX,rot,k.get('mir',''),k.get('usef',True),k.get('usedh',True)),method='Nelder-Mead',options=dict(xatol=.02,fatol=.01,maxiter=400)); b=r if b is None or r.fun<b.fun else b
    return b
NX=np.round(np.arange(-.5,.51,.1),2)
def load(kind):
    m=pd.read_parquet('ac.parquet'); w=m[['rxa','rya','rxc','ryc']].abs().max(axis=1); xm=m.p0_x_a-m.sx*m.p0_z_a; ms=m.t_since_flash_ns_a/1e6
    return m[{'off':m.cos&(w<.05),'kink':m.cos&(w>.05)&(w<.1),'beam':(~m.cosall)&(w<.05)&((xm+15).abs()>60)&(ms>5),'beam_not':(~m.cosall)&(w<.05)&((xm+15).abs()>60)&~(ms>5)}[kind]]
def models():
    M={}; e,F=flux(sky); M['real']=Model(F,e); e,F=flux(sky,flat=True); M['soil']=Model(F,e); e,F=flux(sky,flat=True,lip=0.); M['open']=Model(F,e)
    for h in(3,4,5,6,7,8,9): e,F=flux(flat(h)); M['flat%d'%h]=Model(F,e)
    return M
if __name__=='__main__':
    M=models(); n=0
    print('acceptance W/E by el (all sx)',np.round([ACC[1][(EL>=a)&(EL<b)].sum()/ACC[0][(EL>=a)&(EL<b)].sum() for a,b in zip(EB[:-1],EB[1:])],3))
    for kind in('off',):
        c=load(kind); E,W=counts(c,NX); print(kind,int(E.sum()),int(W.sum()),'bins',((E+W)>0).sum())
        for name in M:
            if name=='real' or name in('soil','open'):
                for uf,ud in((False,False),(False,True),(True,False),(True,True)): r=best(M[name],E,W,NX,usef=uf,usedh=ud); print('  %-6s floor %d offset %d: chi2 %.1f  dh %.2f mm floor %.2f'%(name,uf,ud,r.fun,r.x[0]*ud,abs(r.x[1])*uf))
            else: r=best(M[name],E,W,NX); print('  %-6s: chi2 %.1f  dh %.2f floor %.2f'%(name,r.fun,r.x[0],abs(r.x[1])))
        for mir in('EW','UD','NS'): r=best(M['real'],E,W,NX,mir=mir); print('  mirror',mir,'chi2 %.1f dh %.2f floor %.2f'%(r.fun,r.x[0],abs(r.x[1])))
        rr=np.arange(-180,180,10); v=[best(M['real'],E,W,NX,rot=x).fun for x in rr]; print('  rotation scan',dict(zip(rr.tolist(),np.round(v,0).tolist())))
        rr=np.arange(-20,30,2.); v=[best(M['real'],E,W,NX,rot=x).fun for x in rr]; print('  fine',dict(zip(rr.tolist(),np.round(v,1).tolist())))
