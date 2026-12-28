"""mkvtx.py OUT x y z rin rout tf MODE bx bz [width] -- decay points of 12B for the B4C disc centred at x,y,z (r 32, 2.5 mm) and its CFRP ring (rin,rout,tf); fast-beam pipe axis at bx,bz.
MODE fast: density of the fast beam x carbon (disc + ring); slow: 11B(n,g), exponential from below (lambda 1 mm), density of the thermal beam approximated by the same profile. prints mean columns"""
import sys,io,contextlib,numpy as np
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/fastdata')
from beamden import dens,GX,GZ
out=sys.argv[1]; x,y,z,ri,ro,tf=map(float,sys.argv[2:8]); mode=sys.argv[8]; bx,bz=map(float,sys.argv[9:11]); wid=float(sys.argv[11]) if len(sys.argv)>11 else 1.
D=dens(19.475,(bx,bz),wid,0.); r=np.hypot(GX-x,GZ-z); disc=r<32; ring=(r>ri)&(r<ro); nd=2.52*.2174*.25/12.011*.60221; nr=1.55*.8968*tf/10/12.011*.60221
od,orr=(D*disc).sum()*.16,(D*ring).sum()*.16; print(f'{out} {mode} overlap disc {od:.3f} ring {orr:.3f}; carbon atoms/b: disc {nd*od:.5f} ring {nr*orr:.5f}')
rg=np.random.default_rng(5); n=200000; W=D*(disc*nd+ring*nr) if mode=='fast' else D*disc; p=(W/W.sum()).ravel(); i=rg.choice(p.size,n,p=p); X=GX.ravel()[i]+rg.uniform(-.2,.2,n); Z=GZ.ravel()[i]+rg.uniform(-.2,.2,n); rr=np.hypot(X-x,Z-z); isd=rr<33
u=rg.random(n); Y=np.where(isd,y-1.24+2.48*(u if mode=='fast' else -np.log(1-u*(1-np.exp(-2.5)))/2.5),y-1.25+tf*(.01+.98*u)); s=np.where(isd&(rr>31.98),31.98/rr,1.); X=x+(X-x)*s; Z=z+(Z-z)*s
with open(out,'w') as o: o.write('volume,x_mm,y_mm,z_mm\n'+''.join(f'Slab,{a:.3f},{b:.3f},{c:.3f}\n' for a,b,c in zip(X,Y,Z)))
