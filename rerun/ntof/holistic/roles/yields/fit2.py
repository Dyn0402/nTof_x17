from lib import *; from scipy.optimize import least_squares
z=np.load(D+'stack.npz'); B0=z['B']
B=np.r_[np.arange(1,12,.5),np.arange(12,25,1),np.arange(25,80.1,2.5)]; mid=np.sqrt(B[1:]*B[:-1])
def reb(h): return np.add.reduceat(h,np.searchsorted(B0,B[:-1]-1e-6),axis=-1)
def get(gs,cs=(0,1),arm=slice(None)):
    h=sum(reb(z[f'{g}|{c}|h'])[arm].sum(0) if arm==slice(None) else reb(z[f'{g}|{c}|h'])[arm] for g in gs for c in cs); s=sum(reb(z[f'{g}|{c}|s'])[arm].sum(0) if arm==slice(None) else reb(z[f'{g}|{c}|s'])[arm] for g in gs for c in cs)
    Q=sum(z[f'{g}|{c}|Q'] for g in gs for c in cs); nb=sum(z[f'{g}|{c}|nb'] for g in gs for c in cs); return h-s,np.sqrt(h+s+1),Q,nb
SHc={}
def sh(k,d):
    key=(k,round(d,4))
    if key not in SHc: SHc[key]=shape(B/(1+d),k)
    return SHc[key]
def fit(y,e,Q,nb,lo=1.,cosm=24.,free=('tau',),syst=.01,black=True,dd=None):
    m=B[:-1]>=lo-1e-6; y=y/Q; e=np.sqrt((e/Q)**2+(syst*y)**2); w=np.diff(B)
    def mod(d,tau,th): 
        A=[sh(.5,0.)*0 if th is None else sh(.5,0.),sh(0.,d),np.exp(-B[:-1]/tau)-np.exp(-B[1:]/tau),w*1e-3*nb/Q]; return np.stack(A,1)
    def lin(d,tau):
        A=mod(d,tau,1); yy=y.copy(); use=[0,1,2,3] if cosm is None else [0,1,2]
        if cosm is not None: yy=y-cosm*A[:,3]
        X=A[m][:,use]/e[m][:,None]; s=X.max(0); x=np.linalg.lstsq(X/s,yy[m]/e[m],rcond=None)[0]/s; r=(A[m][:,use]@x-yy[m])/e[m]; return x,r,X
    p0=[.03 if dd is None else dd,29.14]; fr=[i for i,n in enumerate(('d','tau')) if n in free]
    def res(p):
        q=p0.copy(); 
        for i,v in zip(fr,p): q[i]=v
        return lin(*q)[1]
    if fr: o=least_squares(res,[p0[i] for i in fr],diff_step=.01,bounds=([(-.15,15.)[i] for i in fr],[(.6,60.)[i] for i in fr]),x_scale=[(.05,5.)[i] for i in fr]); cv=np.linalg.inv(o.jac.T@o.jac); 
    q=p0.copy()
    for j,i in enumerate(fr): q[i]=o.x[j]
    x,r,X=lin(*q); xe=np.sqrt(np.diag(np.linalg.inv(X.T@X))); tot=[sh(.5,0.).sum()*x[0],sh(0.,q[0]).sum()*x[1],x[2]]
    return dict(d=q[0],tau=q[1],perr=[cv[i,i]**.5 for i in range(len(fr))] if fr else [],thin=tot[0],black=tot[1],n12=tot[2],cos=x[3] if cosm is None else cosm,xe=xe*np.array([sh(.5,0.).sum(),sh(0.,q[0]).sum(),1]+([1] if cosm is None else [])),chi2=(r**2).sum(),ndf=m.sum()-len(x)-len(fr),r=r)
if __name__=='__main__':
    P=['prod_pre27','prod_lead','prod_nolead']; pr=lambda n,f:print(n,f"thin {f['thin']:.1f} black {f['black']:.1f} d {f['d']:.3f} n12 {f['n12']:.1f} tau {f['tau']:.2f} cos {f['cos']:.1f} err {np.round(f['xe'],1)} perr {np.round(f['perr'],3)} chi2 {f['chi2']:.0f}/{f['ndf']}")
    y,e,Q,nb=get(P)
    for lo in(1,2,3.5,6,10): 
        for fr in((),('tau',),('d','tau')): pr(f'lo {lo} {fr}',fit(y,e,Q,nb,lo=lo,free=fr,dd=.05 if "d" in fr else 0.))
    for lo in(25,30): pr(f'late {lo}',fit(y,e,Q,nb,lo=lo,free=('tau',),dd=0.))
    pr('cos free 10',fit(y,e,Q,nb,lo=10,free=('tau',),dd=0.,cosm=None))
    for g in P:
        for c in(0,1): y,e,Q,nb=get([g],(c,)); pr(g+' '+'dp'[c],fit(y,e,Q,nb,lo=3.5,free=('tau',),dd=0.))
    y,e,Q,nb=get(P); f=fit(y,e,Q,nb,lo=1,free=("d","tau"),dd=.05); print(np.c_[B[:-1],f['r'].round(1)].tolist())
