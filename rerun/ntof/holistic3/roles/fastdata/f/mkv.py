"""mkv.py -- decay points for the final B4C runs: OUT dx dz y MODE ; (dx,dz) = disc centre from the pipe axis, pipe axis at (-4.5,-1.8) in the chamber frame. fast: carbon of disc/plate/ring x fast beam; slow: slow beam in the disc, exp from the lower face: lam mm"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/fastdata/f')
from predict import *
out,dx,dz,y,mode=sys.argv[1],*map(float,sys.argv[2:5]),sys.argv[5]; lam=float(sys.argv[6]) if len(sys.argv)>6 else 1.; T=2.4
r=np.hypot(X-dx,Z-dz); p=Path(OL-C0+[dx,dz]).contains_points(np.c_[X.ravel(),Z.ravel()]).reshape(X.shape); disc=r<30.2; ring=(r>30.2)&(r<32.5); plate=p&(r>32.5)
W=DF*(disc*.1343+plate*.141+ring*.10) if mode=='fast' else DS*disc
g=np.random.default_rng(7); n=400000; i=g.choice(W.size,n,p=(W/W.sum()).ravel()); x=X.ravel()[i]+g.uniform(-.2,.2,n); z=Z.ravel()[i]+g.uniform(-.2,.2,n); isd=disc.ravel()[i]; u=g.random(n)
q=np.hypot(x-dx,z-dz); s=np.where(isd&(q>30.18),30.18/q,1.); x=dx+(x-dx)*s; z=dz+(z-dz)*s
yy=np.where(isd,y-T/2+.01+(T-.02)*(u if mode=='fast' else -np.log(1-u*(1-np.exp(-T/lam)))*lam/T),y-T/2+.95*(.01+.98*u))
np.savetxt(out,np.c_[x-4.5,yy,z-1.8],fmt='Slab,%.3f,%.3f,%.3f',header='volume,x_mm,y_mm,z_mm',comments='')
print(out,'disc share',isd.mean().round(3),'mean x,z',(x-4.5).mean().round(1),(z-1.8).mean().round(1))
