"""geo.py -- own geometry of the fibre wrap (outer profile B2, published liner x 11.3/10.6), fast beam density in the chamber frame, attenuation below; proposal births (half even in the fibre, half in the corrected beam)
 coordinates: x, z from the capsule axis at its middle height (chamber frame, x north = D, z east = A), y from the middle height; world = + (-14.78, -35, -9.51)"""
import numpy as np,uproot
from scipy.interpolate import RegularGridInterpolator as RG
from ear2_beam import beam,flux
W='/media/ucla/work/ntof_pass2/'; ME=W+'holistic11/width11/'; D_='/home/dylan/.claude/jobs/22d6414e/tmp/mainfg/data/'
C0=np.array([-14.78,-35.,-9.51]); AX,AZ=-.0489,.1594; NN=(1+AX**2+AZ**2)**.5
O=np.loadtxt(W+'holistic3/xs/new/profile_B2.txt'); PUBL=11.3/10.6
ZA=np.r_[-35,-34,-33,-31,-29,-27,-25,-23,-21,-20,20,21,23,25,27,29,31,33,35,37,39,40,51.]; RA=np.r_[0,3.803,5.287,7.206,8.48,9.375,9.994,10.386,10.6,10.6,10.6,10.6,10.386,9.994,9.375,8.48,7.206,5.747,4.708,4.015,3.621,3.5,3.5]*PUBL
def sr(x,y,z): s=(AX*x+y+AZ*z)/NN; return s,np.sqrt(np.maximum(x*x+y*y+z*z-s*s,0))
def fibre(x,y,z):
    s,r=sr(x,y,z); return (r>np.interp(s,ZA,RA,left=0,right=1.6))&(r<np.interp(s,O[:,0],O[:,1],left=0,right=0))
_n,_ed=flux.per_pulse(); _ec=np.sqrt(_ed[1:]*_ed[:-1]); SH=lambda E:np.interp(E/1e6,[13.6,15,18,20,23,27,32,40,60,100,200],[0,.05,.5,.8,1,.95,.75,.5,.25,.12,.05])
def prof(lo,hi,shape,L=19.65):
    f=uproot.open(D_+f'ear2_profile_july2021_L{L}.root'); b=f['bands'].arrays(library='pd'); H=0
    for _,r in b.iterrows():
        m=(_ec>max(lo,r.e_lo))&(_ec<min(hi,r.e_hi)); w=(_n[m]*shape(_ec[m])).sum()
        if w>0: h,x,z=f[f'prof_{int(r.band):03d}'].to_numpy(); h=np.clip(h,0,None); H=H+w*h/h.sum()
    c=5*(x[1:]+x[:-1]); H=H/H.sum(); return c,H,np.array([(H.sum(1)*c).sum(),(H.sum(0)*c).sum()])
FAST=prof(1.36e7,2e8,SH); SLOW=prof(.0165,.16,lambda E:E**-.5)
DD=np.array(beam.to_chamber(*(FAST[2]-SLOW[2]))); PS=np.array([8.471,5.241]); PF=PS+DD      # slow and fast centre from the capsule axis (page of round 7)
_a=np.radians(beam.HALL_TURN_DEG)
def dens(x,z,P=PF,wid=1.,T=FAST,turn=True,_c={}):
    """fluence per mm2 (arbitrary common scale) at x, z, centroid at P, widened by wid about the centroid"""
    k=id(T)
    if k not in _c: _c[k]=RG((T[0],T[0]),T[1],bounds_error=False,fill_value=0.)
    x=(np.asarray(x,float)-P[0])/wid; z=(np.asarray(z,float)-P[1])/wid
    if turn: X=-x*np.sin(_a)+z*np.cos(_a); Z=-x*np.cos(_a)-z*np.sin(_a)
    else: X,Z=x,z
    return _c[k](np.stack([X+T[2][0],Z+T[2][1]],-1))/wid**2
# attenuation by what lies below, straight up, 1 mm grid
_g=np.arange(-32,32.1,1.); _y=np.arange(-52,68.1,1.)
def _att():
    GX,GZ=np.meshgrid(_g,_g,indexing='ij'); t=np.zeros_like(GX); A=[]
    for y in _y:
        s,r=sr(GX,y,GZ); ra=np.interp(s,ZA,RA,left=-9,right=1.6); R=np.interp(s,O[:,0],O[:,1],left=-9,right=-9); al=(r<ra)&(s<=51); m=(r>=ra)&(r<R); he=(r<ra-.5)&(s<21); A.append(np.exp(-t)); t=t+.1*(m*.0862+(al&~he)*.0753+he*.0075)
    return RG((_y,_g,_g),np.array(A),bounds_error=False,fill_value=1.)
ATT=_att(); att=lambda x,y,z:ATT(np.stack([y,x,z],-1))
def grid(h=.5):
    g=np.arange(-32,32.1,h); y=np.arange(-50,66,h); Y,X,Z=np.meshgrid(y,g,g,indexing='ij'); k=fibre(X,Y,Z); return X[k],Y[k],Z[k]
_gr=grid(); NORM=dens(_gr[0],_gr[2]).mean()
def prop(x,z): return .5+.5*dens(x,z)/NORM        # proposal density of my births, per unit fibre volume, mean 1 (times attenuation: none)
if __name__=='__main__':
    print('fast - slow (chamber)',DD,'fast centre',PF,'fast rms (file axes)',[float(np.sqrt((FAST[1].sum(1-i)*(FAST[0]-FAST[2][i])**2).sum())) for i in(0,1)]); rng=np.random.default_rng(11); P=[]
    while sum(map(len,P))<400000:
        q=rng.uniform([-32,-50,-32],[32,66,32],(2000000,3)); q=q[fibre(*q.T)]; w=prop(q[:,0],q[:,2]); q=q[rng.random(len(q))<w/6]; assert w.max()<6; P.append(q)
    P=np.concatenate(P)[:400000]; r=np.hypot(P[:,0],P[:,2]); print('births',P.mean(0),P.std(0),'max weight',w.max()); P=P+C0
    open(ME+'v_mix.csv','w').write('volume,x_mm,y_mm,z_mm\n'+''.join(f'He3Cap_CFRP,{a:.3f},{b:.3f},{c:.3f}\n' for a,b,c in P))
    X,Y,Z=_gr; A=att(X,Y,Z)
    for nm,w in dict(even=A*0+1,page=dens(X,Z)*A,wide10=dens(X,Z,wid=1.1)*A,wide20=dens(X,Z,wid=1.2)*A,slow=dens(X,Z,PS,T=SLOW)*A,oldaxes=dens(X,Z,np.array([10.9,7.])+FAST[2],turn=False)*A,oldcentre=dens(X,Z,np.array([10.9,7.]),turn=False)*A,centred=dens(X,Z,(0,0))*A).items():
        m=lambda q,k=slice(None):np.average(q[k],weights=w[k]); s=lambda q,k=slice(None):np.sqrt(np.average((q[k]-m(q,k))**2,weights=w[k])); S=sr(X,Y,Z)[0]; b=abs(S)<20; n=S>36; xc,zc=X-AX*Y,Z-AZ*Y; print(f'{nm:10s} sum {w.mean():.3e} mean x {m(X):6.2f} z {m(Z):6.2f} y {m(Y):6.2f} | rms x {s(X):.2f} z {s(Z):.2f} y {s(Y):.1f} | barrel x {s(X,b):.2f} z {s(Z,b):.2f} | neck x {s(X,n):.2f} z {s(Z,n):.2f}')
