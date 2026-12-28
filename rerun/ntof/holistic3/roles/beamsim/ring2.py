"""ring2.py -- as ring.py, with what stands above the exit: the rest of the B-PE core (to 1818.3), the PE floor plug (r = 1.09 cm + 0.0103/cm) and the lead insert in the lower pipe. -> ring2.csv"""
import ring as R,numpy as np,pandas as pd
sPb=lambda E:np.interp(E,R.E0,np.array([7.8,5.2,5.4,5.7,5.6,4.6,4.4,4.6,4.5,3.0,2.8]))*11.35/207.2*.6022
base=R.segs
def prof(plug=True,ins=1895.,insr=None,L=19.475,n=40,kind='cone'):
    d=R.d; rng=np.random.default_rng(1); g=np.arange(-45,46); H=np.zeros((90,90)); wt=R.W0*np.interp(R.E,*R.S['TALYS-1.6'],left=0,right=R.S['TALYS-1.6'][1][-1]); Lc=L*100; px=(d['x']+10.8).astype(float); pz=(d['z']-9.86).astype(float); py=d['y'].astype(float); sf,sp,sl=R.sFe(R.E),R.sPE(R.E),sPb(R.E)
    G=[(a,b,r0,r1,sf if b<1715 else sp,99) for a,b,r0,r1 in base(kind)]
    if plug: G+=[(1813.2,1818.3,1.09,1.09,sp,99),(1818.3,1823.3,1.09,1.142,sp,99),(1823.3,1830.3,1.142,1.214,sp,4.7)]
    if ins:
        rr=(lambda z:1.09+.010345*(z-1818.27)) if insr is None else (lambda z:insr); G+=[(1849.9,ins,rr(1849.9),rr(ins),sl,8.)]
    for _ in range(n):
        r=3.6*np.sqrt(rng.random(len(px))); a=2*np.pi*rng.random(len(px)); qx,qz=r*np.cos(a),r*np.sin(a); T=np.zeros(len(px)); ok=np.ones(len(px),bool)
        at=lambda z:np.hypot(px+(z-py)/(Lc-py)*(qx-px),pz+(z-py)/(Lc-py)*(qz-pz))
        for z in(758.2,858.2): ok&=at(z)<10
        for z0,z1,r0,r1,mat,ro in G:
            m=max(4,int((z1-z0)/4)); zz=z0+(np.arange(m)+.5)*(z1-z0)/m
            for z in zz: q=at(z); T+=mat*(z1-z0)/m*((q>r0+(r1-r0)*(z-z0)/(z1-z0))&(q<ro))
        H+=np.histogram2d(qx*10,qz*10,[g,g],weights=wt*ok*np.exp(-T))[0]*(3.6/3.2)**2/n*60
    return H
P=(('(6,0)',(6.,0.),-.0815,.0973),('(10,4.5)',(10.,4.5),-.019,.113),('(0,0) upright',(0.,0.),0,0)); B=R.profile(black=True); c0={k:R.carbon(B,o,a,z) for k,o,a,z in P}; rows=[]
for nm,H in(('black',B),('bore only',prof(False,None)),('+ PE plug',prof(True,None)),('+ PE plug + lead insert to 18.95 m (hall_g4, ours)',prof()),('+ PE plug + lead insert to 19.20 m (FLUKA)',prof(ins=1919.9)),('+ PE plug + lead rings of 45 mm bore',prof(insr=2.25)),('wide steps + PE plug',prof(True,None,kind='wide'))):
    x=np.arange(-44.5,45); q=np.hypot(*np.meshgrid(x-(H.sum(1)*x).sum()/H.sum(),x-(H.sum(0)*x).sum()/H.sum(),indexing='ij')); o=np.argsort(q.ravel()); cu=np.cumsum(H.ravel()[o])/H.sum(); f=lambda p:q.ravel()[o][np.searchsorted(cu,p)]
    r=dict(case=nm,total=H.sum()/B.sum(),r50=f(.5),r90=f(.9),r99=f(.99),beyond25=1-cu[np.searchsorted(q.ravel()[o],25)]); r.update({'12B '+k:R.carbon(H,oo,a,z)/c0[k] for k,oo,a,z in P}); rows.append(r); print({k:v if isinstance(v,str) else round(float(v),3) for k,v in r.items()},flush=True)
z=np.load('prof_ours_shielding.npz')
for k in('direct','all'): print('hall_g4',k,{n:round(R.carbon(z[k],o,a,q)/c0[n],3) for n,o,a,q in P})
pd.DataFrame(rows).to_csv('ring2.csv',index=False)
