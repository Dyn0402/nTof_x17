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

ALL=J; R=[]
for c in ('all','pl','wa','li','ls','li+ls','T<6','T>9'):
    J=(ALL if c=='all' else ALL[ALL.cls.isin(c.split('+'))] if c[0]!='T' else ALL[ALL.T1<6] if c=='T<6' else ALL[ALL.T1>9]).reset_index(drop=True); W=(J.wt*spec(J.T1.to_numpy(),F12[2])).to_numpy(); m=mc(0); m=m[sel(m)]; w=W[m.k]; R.append(dict(cls=c,n=len(m),share=w.sum(),ke2=(w*J.ke2.to_numpy()[m.k]).sum()/w.sum(),**st(m,w)))
R=pd.DataFrame(R); R['share']/=R['share'][0]; os.chdir(HERE); R.to_csv('ok_cls.csv',index=False); print(R.round(3).to_string())
