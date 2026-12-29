"""ok.py -- middle-plane distance o and kink k of A-C lines: data (cosmics and displaced pairs subtracted) against Geant4 with extra angle error s, and with extra kinks t in the middle. -> ok.csv"""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2); sys.argv=['x']
import simlib; from model3 import *; from lib import load
J=crossing(); J=J[((J.arm1==2)&(J.arm2==3))|((J.arm1==3)&(J.arm2==2))].reset_index(drop=True)
def obs(P1,T1,P2,T2):
    a=P1[:,:2]-P1[:,2:]*T1; b=P2[:,:2]-P2[:,2:]*T2; m=(a+b)/2; k=T2-T1; o=b-a; sg=np.sign(P2[:,2]-P1[:,2])[:,None]
    r=np.hypot(m[:,0]+12.2,0*m[:,0]); return pd.DataFrame(dict(ox=o[:,0],oy=o[:,1],kx=k[:,0],ky=k[:,1],r=r,y=m[:,1]+35,cx=(o*k*sg)[:,0],cy=(o*k*sg)[:,1]))
def mc(s,t=0.,rep=4,seed=1):
    r=np.random.default_rng(seed); j=J; k=np.tile(np.arange(len(j)),rep); P=[];T=[]
    for i in '12':
        p=j[[f'g{c}{i}' for c in 'xyz']].to_numpy(float)[k]; v=j[[f'p{c}{i}' for c in 'xyz']].to_numpy(float)[k]; q=v[:,:2]/v[:,2:]; a=j['arm'+i].to_numpy()[k]; e=np.zeros_like(q)
        if s is not None:
            for l,c in ((2,'A'),(3,'C')): e[a==l]=simlib.err(q[a==l],c,r,'cos',s)
        P.append(p);T.append(q+e)
    if t: g=r.normal(size=T[0].shape)*t; c=P[1][:,:2]*0; T[1]=T[1]+g; P[1]=P[1].copy(); P[1][:,:2]+=P[1][:,2:]*g     # kink t in the plane z = 0, the line still passes through the same point
    z=obs(P[0],T[0],P[1],T[1]); z['k']=k; return z
sel=lambda z:(z.r>=20)&(z.r<60)&(z.y.abs()<45)&(z.kx.abs()<.45)&(z.ky.abs()<.45)&(z.ox.abs()<60)&(z.oy.abs()<60)
def st(z,w):
    out={}
    for c,f in (('ox',1),('oy',1),('kx',1e3),('ky',1e3)): x=np.abs(z[c].to_numpy()); i=np.argsort(x); u=np.cumsum(w[i]); out[c]=f*x[i][min(np.searchsorted(u,.68*u[-1]),len(x)-1)]
    return out
def stretchJ(f):
    J=XB; P=[J[[f'g{c}{i}' for c in 'xyz']].to_numpy(float) for i in '12']; V=[J[[f'p{c}{i}' for c in 'xyz']].to_numpy(float) for i in '12']; T=[v[:,:2]/v[:,2:] for v in V]; tb=(T[0]+T[1])/2; k=(T[1]-T[0])*f; a=[P[i][:,:2]-P[i][:,2:]*T[i] for i in (0,1)]; m=(a[0]+a[1])/2; o=(a[1]-a[0])*f; J=J.copy()
    for i,g in ((0,-.5),(1,.5)):
        t=tb+g*k; q=m+g*o+P[i][:,2:]*t; I=str(i+1); ok=np.ones(len(J),bool)
        for c,x in (('gx',q[:,0]),('gy',q[:,1]),('px',t[:,0]*V[i][:,2]),('py',t[:,1]*V[i][:,2])): J[c+I]=np.where(ok,x,J[c+I])
    return J

XB=J.copy(); R=[]; W=(XB.wt*spec(XB.T1.to_numpy(),F12[2])).to_numpy(); os.chdir(HERE)
for q in (1.,1.15,1.2,1.25,1.3,1.35): J=stretchJ(q); m=mc(0); m=m[sel(m)]; R.append(dict(stretch=q,**st(m,W[m.k])))
R=pd.DataFrame(R); R.to_csv('ok_stretch.csv',index=False); print(R.round(1).to_string())
