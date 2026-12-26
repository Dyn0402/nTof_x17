"""et.py -- fit in energy AND time. N(E,t) = S12(E) e(t;tau) + Sc(E) g(t) + [cos(E) + A8 i8 R(E) S12(E)/norm] ; S12, Sc free in every energy bin, g(t) free in every time bin (or a power law with a free exponent), captures absent above ECAP.
R(E) = shape ratio 8Li/12B from Geant4 (1 until given). Alternating exact Poisson Newton in blocks -> joint Gauss-Newton with full covariance."""
from base import *
import os
def offg(sg=0.):
    """beam-off spectrum with the gains of the beam windows (their gainoff.csv, own arithmetic with calo's response)"""
    K=np.array([[38.55,42.87],[50.,50.],[71.22,68.25],[45.64,58.01]]).ravel(); r=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/calo/b12_response.csv'); F=r.f.to_numpy(); C=r.c.to_numpy(); g=pd.read_csv('../lifetime/gainoff.csv'); G=(g.g+sg*g.eg).to_numpy()
    i=zo.i.to_numpy(); E=zo.E.to_numpy(float); P=F[i]*E/(1+C[i]*E)*G[i]; E2=P/np.maximum(F[i]-C[i]*P,.05); return np.histogram2d(i,E2,[np.arange(9)-.5,EB])[0]
OG=offg()
def prep(edges,t=(12,79),bars=range(8),runs=None,cosm=OG,cls=(0,1)):
    r=np.ones(len(RUN),bool) if runs is None else runs; k=ts(*t); T=np.r_[TB[:-1][k],TB[1:][k][-1]]; X=H[r][:,list(bars)][:,:,:,k][...,0][...,list(cls)].sum((0,1,4)).astype(float); X=X.reshape(len(EB)-1,-1); C=cosm[list(bars)].sum(0); nb=NB[r][:,list(cls)].sum(); q=QQ[r][:,list(cls)].sum()
    N=np.array([X[es(a,b)].sum(0) for a,b in zip(edges[:-1],edges[1:])]); c=np.array([C[es(a,b)].sum() for a,b in zip(edges[:-1],edges[1:])]); i8=(I8[r]*NB[r].sum(1)).sum()/NB[r].sum()*nb+q*np.exp(-.045/1.21)
    A=H[r][:,list(bars)][:,:,:,k][...,1].sum((0,1,3,4)).astype(float); acc=np.array([A[es(a,b)].sum() for a,b in zip(edges[:-1],edges[1:])])/k.sum()
    return dict(N=N,cos=c/TOFF*nb*1e-3,ec=np.sqrt(c)/TOFF*nb*1e-3,x8=i8*1e-3,T=T,E=edges,nb=nb,acc=acc)
def fitET(d,a8=(11.3,1.3),R=None,ecap=8.4,gmode='free',gpri=None,drift=False,cosfree=False,li9=0.,smooth=None,gn=4.,kerr=.01):
    """a8=(value,error) prior in 3.3-7.5 MeV; error None = free. gmode free | power | maxw"""
    N,T,E=d['N'],d['T'],d['E']; ne,nt=N.shape; dt=np.diff(T); cap=E[:-1]<ecap-1e-6; nc=cap.sum(); inn=(E[:-1]>=3.3-1e-6)&(E[1:]<=7.5+1e-6); R=np.ones(ne) if R is None else np.asarray(R)
    g0=powr(T,4.,T[0]); g0/=g0.sum(); s0=np.maximum((N-(d['cos']+d['acc'])[:,None]).sum(1),10)
    # params: tau, a8, lnS12(ne), Sc(nc), g(nt-1 ratios) or n, cosscale, drift
    ng=nt-1 if gmode=='free' else 1; gt=g0/g0[0]
    late=T[:-1]>=40; S=np.maximum((N-(d['cos']+d['acc'])[:,None])[:,late].sum(1)/expo(T,29.)[late].sum(),1e-3)
    Sc=np.maximum((N[cap]-(d['cos']+d['acc'])[cap][:,None]-S[cap][:,None]*expo(T,29.)).clip(0)[:,:8].sum(1),1)/g0[:8].sum()
    p=np.r_[29.,a8[0],S/S,Sc/Sc,np.ones(ng) if gmode=='free' else 4.,1.,0.]; iT,iA=0,1; iS=slice(2,2+ne); iC=slice(2+ne,2+ne+nc); iG=slice(2+ne+nc,2+ne+nc+ng); iK=2+ne+nc+ng; iD=iK+1
    def parts(p):
        s=p[iS]*S; e=expo(T,p[iT]); f=powr if gmode!='maxw' else maxw
        g=np.r_[g0[0],g0[1:]*p[iG]] if gmode=='free' else f(T,p[iG][0],T[0])/f(T,4.,T[0]).sum()
        sc=np.zeros(ne); sc[cap]=p[iC]*Sc; s8=s*R; s8=s8/s8[inn].sum(); return s,e,g,sc,s8
    def mu(p): s,e,g,sc,s8=parts(p); return s[:,None]*e+sc[:,None]*g+((d['cos']*p[iK]+d['acc'])[:,None]+p[iA]*d['x8']*s8[:,None])*dt*(1+li9)
    npar=len(p); fix=np.zeros(npar,bool); fix[iD]=True
    pri=np.zeros((npar,2)); pri[iA]=(a8[0],1/a8[1]**2 if a8[1] else 0); pri[iK]=(1.,1/kerr**2 if not cosfree else 1/.1**2)
    if gmode!='free': pri[iG]=(4.,1/.5**2 if gpri is None else 1/gpri**2)
    PM=np.diag(pri[:,1])
    if gmode=='free' and smooth:      # g = power law (exponent gn) x (1+correlated deviation): smooth=(sigma, length in ms, independent sigma)
        gg=powr(T,gn,T[0]); p0g=(gg/gg[0])[1:]/(g0/g0[0])[1:]; tm=(T[1:]+T[:-1])[1:]/2; Cg=smooth[0]**2*np.exp(-(tm[:,None]-tm)**2/2/smooth[1]**2)+np.eye(nt-1)*smooth[2]**2+(np.log(tm/T[0])[:,None]*np.log(tm/T[0]))*.5**2
        pri[iG,0]=p0g; PM[iG,iG]=np.linalg.inv(Cg*p0g[:,None]*p0g)
    def J(p):
        s,e,g,sc,s8=parts(p); m=np.zeros((npar,ne,nt)); h=1e-3; m[iT]=s[:,None]*(expo(T,p[iT]+h)-expo(T,p[iT]-h))/2/h; m[iA]=d['x8']*s8[:,None]*dt
        for i in range(ne):
            m[2+i,i]=S[i]*e; 
            u=S[i]*R[i]/(s*R)[inn].sum(); m[2+i,i]+=p[iA]*d['x8']*u*dt
            if inn[i]: m[2+i]-=p[iA]*d['x8']*s8[:,None]*u*dt
        for j,i in enumerate(np.flatnonzero(cap)): m[iC.start+j,i]=Sc[j]*g
        if gmode=='free':
            for j in range(nt-1): m[iG.start+j,:,j+1]=sc*g0[j+1]
        else: q=p.copy(); q[iG]+=h; m[iG.start]=(mu(q)-mu(p))/h
        m[iK]=d['cos'][:,None]*dt; return m.reshape(npar,-1)
    n=N.ravel(); nll=lambda p:(lambda m:1e30 if (m<=0).any() else 2*(m-n+np.where(n>0,n*np.log(np.maximum(n,1)/m),0)).sum()+(p-pri[:,0])@PM@(p-pri[:,0]))(mu(p).ravel())
    fr=~fix; L=nll(p); lam=1e-3
    for it in range(400):
        m=mu(p).ravel(); j=J(p)[fr]; F=(j/m)@j.T; G=j@((n-m)/m)-(PM@(p-pri[:,0]))[fr]; F+=PM[np.ix_(fr,fr)]; D=np.diag(np.diag(F)); 
        while True:
            q=p.copy(); q[fr]+=np.linalg.solve(F+lam*D,G); L2=nll(q)
            if L2<L+1e-9 or lam>1e8: break
            lam*=5
        dn=L-L2; p=q; L=L2; lam=max(lam/5,1e-9)
        if dn<1e-6 and it>5: break
    m=mu(p).ravel(); j=J(p)[fr]; F=(j/m)@j.T+PM[np.ix_(fr,fr)]; C=np.linalg.pinv(F); s,e,g,sc,s8=parts(p); chi=2*(m-n+np.where(n>0,n*np.log(np.maximum(n,1)/m),0)).sum(); idx=np.flatnonzero(fr)
    return dict(tau=p[iT],err=C[0,0]**.5,a8=p[iA],ea8=C[1,1]**.5,chi2=chi,ndf=n.size-fr.sum()+(np.diag(PM)[fr]>0).sum(),S12=s,Sc=sc,g=g,eg=np.sqrt(np.diag(C))[iG] ,mu=m.reshape(ne,nt),n=p[iG][0] if gmode!='free' else 0,k=p[iK],T=T,s8=s8,it=it,C=C)
def sh(l,o): print(f"{l:52s} tau {o['tau']:.3f}+-{o['err']:.3f}  A8 {o['a8']:.2f}+-{o['ea8']:.2f} n {o['n']:.2f} cos {o['k']:.3f} chi2 {o['chi2']:.0f}/{o['ndf']} it {o['it']}",flush=True)
ED=np.array([2.5,2.9,3.3,3.7,4.1,4.5,5.1,5.7,6.5,7.5,8.5,9.5,10.5,13,20])
_z=np.load('sim.npz'); RL=np.full(len(ED)-1,.95)   # Geant4: 8Li/12B is flat in energy within its errors (sim.py)
