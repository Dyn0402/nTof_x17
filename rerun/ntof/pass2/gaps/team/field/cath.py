"""Cathode-side faults with a real layer structure: mesh z=0 (0), nominal cathode plane z=29.5, window (0 V) at z=34.5. 2-D periodic-ish (Neumann) in x.
(a) uniform 1-D: insulating foil surface facing the gas at potential Vs; (b) floating patch of half-width a on the cathode: Vs from capacitive division / charge; (c) copper sagging off the foil.
Reports for tracks at the patch centre: collected depth (field lines from the mesh), v_ang (arrival-position slope), T, v_ang x T."""
import numpy as np, laplace as L
b=.96; L.b=b; g=29.5; h=.5; L.nz=int(g/h)+1; L.z=np.arange(L.nz)*h; L.g=g
x=L.x
def track(V,X,tan=.3,gap=g):
    """a muon with slope tan through x=X at mid gap; electrons at depth zz drift to the mesh; return collected depth range, T, dx/dt/tan"""
    zz=np.linspace(.25,gap-.25,60); p,t,l=L.drift(V,X+tan*(zz-gap/2),zz); ok=~l
    if ok.sum()<8: return None
    s=np.polyfit(t[ok],p[ok],1)[0]; p0,t0,_=L.drift(V,np.full(60,float(X)),zz); s0=np.polyfit(t0[ok],p0[ok],1)[0]   # subtract the tilt of a head-on track
    return ok.mean()*gap,t[ok].max(),(s-s0)/tan,np.polyfit(zz[ok],p0[ok],1)[0]
if __name__=='__main__':
    n0=track(L.solve(cath=1.),75.); print('nominal depth %.1f T %.2f v %.3f'%n0[:3])
    print('patch centred at x=75 mm, half width a, potential Vs/HV: collected depth, T ratio, v_ang ratio, v x T (mm)')
    for a in (15,30,60,200):
        for vs in (.9,.7,.5,.2,0.,1.1,1.2):
            c=np.where(abs(x-75)<=a,vs,1.); r=track(L.solve(cath=c),75.)
            print(f'  a {a:4d} Vs {vs:.1f}: '+('no collection' if r is None else f'depth {r[0]:.1f}  T {r[1]/n0[1]:.3f}  v {r[2]/n0[2]:.3f}  vxT {r[1]*r[2]/n0[1]/n0[2]*g:.1f}'),flush=True)
