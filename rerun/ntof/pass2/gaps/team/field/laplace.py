"""2-D FD Laplace of the drift volume edge. x=0 the field-cage board face, mesh z=0 (0 V), cathode z=30 (V=1). Ring copper on the board face at 5-10,15-20,25-30 mm.
FR4 between rings: (i) linear between neighbours (charged up / resistive wall). Window (0 V) at z=35 above the cathode, cathode is an equipotential so the volume above does not matter.
Far side x=150: Neumann. Electrons follow E; v=E^b. For tracks sampled at x0 columns: T(x), collected depth, slope bias."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
h=.5; nx,nz=300,61; z=np.arange(nz)*h; x=np.arange(nx)*h; b=.65; g=30.
def solve(wall=None,cath=None,geom=None):
    """wall: V at x=0 for each z (nan = Neumann); cath: V(x) on z=30; geom: gap(x) for a tilted foil, imposed by a coordinate stretch (Laplacian approximated on the grid by masking)"""
    I=np.arange(nx*nz).reshape(nx,nz); F=np.full((nx,nz),np.nan); F[:,0]=0
    if geom is None: F[:,-1]=1 if cath is None else cath
    else:
        for i in range(nx): F[i,z>=geom[i]-1e-9]=1
    if wall is not None: w=np.array(wall,float); k=np.isfinite(w); k[0]=k[-1]=False; F[0,k]=w[k]
    r,c,d=[],[],[]; rhs=np.zeros(nx*nz); fx=np.isfinite(F)
    ii=I[fx]; r+=list(ii); c+=list(ii); d+=[1.]*len(ii); rhs[ii]=F[fx]
    P=np.argwhere(~fx)
    for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
        a,q=P[:,0]+di,P[:,1]+dj; a=np.where(a<0,1,np.where(a>=nx,nx-2,a)); r+=list(I[P[:,0],P[:,1]]); c+=list(I[a,q]); d+=[-1.]*len(P)
    r+=list(I[~fx]); c+=list(I[~fx]); d+=[4.]*len(P)
    return sl.spsolve(sp.csr_matrix((d,(r,c)),(nx*nz,)*2).tocsc(),rhs).reshape(nx,nz)
def drift(V,x0,z0):
    Ex,Ez=np.gradient(V,h); f=lambda A,p,q:(lambda i,j,u,w:A[i,j]*(1-u)*(1-w)+A[i+1,j]*u*(1-w)+A[i,j+1]*(1-u)*w+A[i+1,j+1]*u*w)(*(lambda i,j:(i,j,p/h-i,q/h-j))(np.clip((p/h).astype(int),0,nx-2),np.clip((q/h).astype(int),0,nz-2)))
    p,q=x0.astype(float).copy(),z0.astype(float).copy(); t=np.zeros(len(p)); live=np.ones(len(p),bool); E0=1/g; lost=np.zeros(len(p),bool)
    for _ in range(4000):
        if not live.any(): break
        ex,ez=f(Ex,p[live],q[live]),f(Ez,p[live],q[live]); e=np.hypot(ex,ez)+1e-12; ds=np.minimum(.1,np.maximum(q[live],.02)); 
        p[live]-=ds*ex/e; q[live]-=ds*ez/e; t[live]+=ds/(e/E0)**b
        o=np.flatnonzero(live); end=q[o]<.03; bad=(p[o]<=0)|(q[o]>g+.1); lost[o[bad]]=1; live[o[end|bad]]=False
    lost|=live; return p,t,lost
def rings(v1,v2,v3,bare='linear'):
    w=np.full(nz,np.nan); w[(z>=5)&(z<=10)]=v1; w[(z>=15)&(z<=20)]=v2; w[(z>=25)]=v3
    k=np.isfinite(w); return np.interp(z,np.r_[0,z[k]],np.r_[0,w[k]])
def report(nm,V,gap=30.):
    out=[]
    for X in (5,10,20,30,40,60,100):
        zz=np.linspace(.5,gap-.5 if np.isscalar(gap) else np.interp(X,x,gap)-.7,40); p,t,l=drift(V,np.full(40,float(X)),zz); ok=~l
        if ok.sum()<10: out.append(f'{X}: lost {l.mean():.0%}'); continue
        T=t[ok].max(); s=np.polyfit(t[ok],p[ok],1)[0]*T/30; v=np.polyfit(t[ok],zz[ok],1)[0]
        out.append(f'{X}: T{100*(T/29.5-1):+.0f}% lost{l.mean()*30:.0f}mm tan{np.polyfit(zz[ok],p[ok],1)[0]:+.3f} dx{(p[ok]-X)[-1]:+.1f}')
    print(nm.ljust(34),' | '.join(out),flush=True)
if __name__=='__main__':
    print('columns at x mm from the board: dT, lost depth, tan bias (+ = away from wall with depth), displacement of deepest charge [mm]')
    for nm,r in (('nominal 1/3,2/3,1',(1/3,2/3,1)),('R ring1-gnd shorted 0,1/2,1',(0,.5,1)),('R ring1-2 shorted 1/2,1/2,1',(.5,.5,1)),('R ring2-3 shorted 1/2,1,1',(.5,1,1)),('chain open at gnd: all rings at HV',(1,1,1)),('chain open at top: ring1,2 at 0',(0,0,1)),('pogo open, rings all 0',(0,0,0))):
        report(nm,solve(rings(*r)))
    report('bare wall, no rings (Neumann)',solve(None))
    # cathode defects: island floating at .85 HV for x in 60-110; resistive cathode gradient; wedge
    X=x; c=np.where((X>60),.85,1.); report('cathode half x>60 at 0.85 HV',solve(rings(1/3,2/3,1),cath=c))
    c=1-.15*np.clip((X-20)/130,0,1); report('cathode gradient 15% over 130mm',solve(rings(1/3,2/3,1),cath=c))
