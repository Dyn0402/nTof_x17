"""bundle.py -- one joint fit of six photos (10 August: 072335924, 072337037, 072354818; 22 July: 081055216, 081059546, 081103294): poses, one focal factor and one radial term (same 24 mm lens), flange centre and height, capsule centre for each day. OD of the capsule from the depth of its fitted centre. Bootstrap over clicks. -> bundle.csv"""
import numpy as np,pandas as pd,sys; sys.dont_write_bytecode=True; import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('aug10.py').read().split("r=np.random.default_rng(0)")[0])
from od_refit import U
from od4 import M
E={n:dict(c=d['c'],fl=d['fl'],cap=d['cap'],day=0) for n,d in D.items()}
for n,u in U.items(): E[n]=dict(c=u,fl=None,cap=tuple(M[n]['bar']),day=1)
wpx={'072335924':78.8,'072337037':75.2,'072354818':83.,'081055216':111.,'081059546':91.,'081103294':86.}; ew={'072335924':1.2,'072337037':1.2,'072354818':2.5,'081055216':3.,'081059546':3.,'081103294':3.}
N=list(E); NP=len(N)*6
def proj(p,g,X):
    v=Ro.from_rotvec(p[:3]).apply(X-p[3:6]*1000); x,y=v[:,0]/v[:,2],v[:,1]/v[:,2]; k=1+g[1]*(x*x+y*y); return np.c_[1500+g[0]*f0*x*k,2000+g[0]*f0*y*k],v[:,2]
def res(P,j,use,R):
    g=P[NP:NP+2]; fc=P[NP+2:NP+5]*100; cap=P[NP+5:NP+11].reshape(2,3)*100; o=[(g[0]-1.0)/.04,(g[1])/.05,(fc[1]+508)/15]
    for i,n in enumerate(N):
        if n not in use: o+=list((P[6*i:6*i+6]-P0[6*i:6*i+6])); continue
        p=P[6*i:6*i+6]; d=E[n]; X=np.array([K[k] for k in d['c']],float); uv=np.array(list(d['c'].values()),float)+j[n][0][:len(X)]; o+=list(((proj(p,g,X)[0]-uv)/10).ravel()); c,z=proj(p,g,cap[d['day']][None]); o+=list(((c[0]-np.array(d['cap'])-j[n][2])/8))
        if d['fl']:
            C=np.c_[fc[0]+R*np.cos(th),0*th+fc[1],fc[2]+R*np.sin(th)]; u=proj(p,g,C)[0]; q=(u[:,0].min(),u[:,0].max(),u[:,1].min(),u[:,1].max()); o+=[(a-b-e)/4 for a,b,e in zip(q,d['fl'],j[n][1]) if b is not None]
    return np.array(o)
P0=[]
for n in N:
    if E[n]['fl']: P0+=list(fit(E[n]).x[:6])
    else:
        from od4 import C as CC; P0+=list(np.r_[Ro.from_matrix(CC[n].R).as_rotvec(),np.array(CC[n].c)/1000])
P0=np.r_[P0,1.02,0,0,-5.08,.3,-.14,-.36,-.08,-.14,-.36,-.08]; zero=lambda:{n:(np.zeros((4,2)),np.zeros(4),np.zeros(2)) for n in N}
def run(use,j,R=142.5): return least_squares(res,P0,args=(j,use,R),loss='soft_l1').x
def od(P): 
    cap=P[NP+5:NP+11].reshape(2,3)*100; return {n:wpx[n]*proj(P[6*i:6*i+6],P[NP:NP+2],cap[E[n]['day']][None])[1][0]/(P[NP]*f0) for i,n in enumerate(N)}
r=np.random.default_rng(5); rows=[]
for nm,use in (('all six',N),('10 August only',N[:3]),('22 July only',N[3:])):
    P=run(use,zero()); a=od(P); s0=[(R,(res(run(use,zero(),R),zero(),use,R)**2).sum()) for R in (134,138,142.5,147,151)]; print("flange radius: cost",[(q[0],round(float(q[1]),1)) for q in s0], "OD mean at these",[round(float(np.mean([od(run(use,zero(),R))[n] for n in use])),2) for R in (138,142.5,147)]); q=res(P,zero(),use,142.5); print('\n',nm,'cost',(q**2).sum().round(1),'f %.3f k1 %.3f'%tuple(P[NP:NP+2]),'flange',(P[NP+2:NP+5]*100).round(0),'capsule Aug',(P[NP+5:NP+8]*100).round(0),'July',(P[NP+8:NP+11]*100).round(0)); B=[]
    for k in range(40):
        j={n:(r.normal(0,8,(4,2)),r.normal(0,3,4),r.normal(0,6,2)) for n in N}; b=od(run(use,j,142.5+r.normal(0,.5))); B.append([b[n]*(1+r.normal(0,ew[n]/wpx[n])) for n in use])
    B=np.array(B); C=np.cov(B.T); w=1/np.diag(C); mean=(np.array([a[n] for n in use])*w).sum()/w.sum(); em=np.std((B*w).sum(1)/w.sum())
    for n,e in zip(use,np.sqrt(np.diag(C))): print('  ',n,'OD %.2f +- %.2f'%(a[n],e)); rows.append(dict(set=nm,photo=n,OD=a[n],err=e))
    rows.append(dict(set=nm,photo='mean',OD=mean,err=em)); print('   mean %.2f +- %.2f'%(mean,em))
pd.DataFrame(rows).to_csv('bundle.csv',index=False)
