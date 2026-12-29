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
D=load(); D=D[(D.pair=='AC')&(D.w>=0)]; NB_=('mv2' in D); o=pd.read_parquet('cache/pairs_off.parquet'); o=o[o.pair=='AC']; os.chdir(HERE); print('base = doca/height cut?',D.base.mean(),D.doca.max(),D.vy.abs().max())
def ob(z): P=lambda i:z[[f'p0_{c}{i}' for c in 'xyz']].to_numpy(float); T=lambda i:z[[f'd_x{i}',f'd_y{i}']].to_numpy(float)/z[[f'd_z{i}']].to_numpy(float); return obs(P(1),T(1),P(2),T(2))
q=D[D.inn].drop_duplicates(['run','sub','pid']); u=D[D.off]; Q,U,OO=ob(q),ob(u),ob(o); Q['w']=q.w.to_numpy(); U['w']=u.w.to_numpy(); R=[]
for n,sl in {'8-26':(0,1),'26-76':(2,)}.items():
    x,y,z=Q[sel(Q)&Q.w.isin(sl)],U[sel(U)&U.w.isin(sl)],OO[sel(OO)]; X=pd.concat([x,y,z]); w=np.r_[np.ones(len(x)),-np.full(len(y),16/450),-np.full(len(z),sum(LIVE[s] for s in sl)/BOFF)]; b=st(X,w); rg=np.random.default_rng(1); B=pd.DataFrame([st(X,w*rg.poisson(1,len(w))) for _ in range(150)]).std(); R.append(dict(sample='data '+n,n=len(x),net=w.sum(),**b,**{c+'_e':B[c] for c in B.index}))
R.append(dict(sample='muons beam off',n=int(sel(OO).sum()),**st(OO[sel(OO)],np.ones(sel(OO).sum()))))
W=(J.wt*spec(J.T1.to_numpy(),F12[2])).to_numpy()
for s,t in ((None,0),(0,0),(.01,0),(.02,0),(.03,0),(.043,0),(.06,0),(0,.05),(0,.07),(0,.09),(.02,.06)): m=mc(s,t); m=m[sel(m)]; R.append(dict(sample=f'Geant4 s {s} middle {t}',n=len(m),**st(m,W[m.k])))
R=pd.DataFrame(R); R.to_csv('ok.csv',index=False); pd.set_option('display.width',200); print(R.round(2).to_string())
