"""c1fit.py -- per bar: counts(E range, t) = norm_E x (net counts of 6 other bars) x (1 - beta_E*d(t)) + cosmics(gain g). d(t)=a*(exp(-(t-20)/T) - mean) ; fits none / g / a / both. beta from the bar's own 45-79 (plus all-time) spectrum."""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic2/lifetime']; import os; cw=os.getcwd(); os.chdir('/media/ucla/work/ntof_pass2/holistic2/lifetime'); 
from ev import E_of,mV_of; os.chdir(cw)
import c1,numpy as np; from c1 import B,TT,ES,N; from scipy.optimize import least_squares
import functools; _n=c1.net; _C={}
def net(i,E,cs):
    k=(i,E,float(cs.sum()))
    if k not in _C: _C[k]=_n(i,E,cs=cs)
    return _C[k]
t=np.array(TT,float); tm=(t[1:]+t[:-1])/2; tm=np.minimum(tm,1e9); w=np.diff(t); zo=B.zo; Ei=zo.E.to_numpy(); ii=zo.i.to_numpy(); nb=B.NB.sum()
@functools.lru_cache(None)
def cosm(i,g):
    e=Ei[ii==i]; a,b=i//2,i%2; e=E_of(a,b,mV_of(a,b,e)*g) if g!=1 else e; return np.array([((e>=x)&(e<y)).sum() for x,y in ES])/B.TOFF*nb*1e-3
G=np.arange(.7,1.61,.02); 
def go(i,mode,T=30.,ex=(4,),ret=False,es=range(6)):
    es=list(es); ref=[j for j in range(8) if j!=i and j not in ex]; R=np.zeros((6,12));Rv=R.copy();n=R.copy();v=R.copy()
    for k,E in enumerate(ES):
        n[k],v[k]=net(i,E,np.zeros(8))
        for j in ref: a,b=net(j,E,np.ones(8)); R[k]+=a; Rv[k]+=b
    CG=np.array([cosm(i,g) for g in G])
    H=B.H[:,i][...,0].sum((0,2,3) if 0 else (0,2,3)) if 0 else None
    # beta: d ln N/d ln g of each range by moving the edges of the late 12B spectrum
    h=B.H[:,i][:,:,B.ts(25,60)][...,0].sum((0,2,3)); cum=np.r_[0,np.cumsum(h)]; F=lambda e:np.interp(e,B.EB,cum); q=lambda g:np.array([F(min(y/g,60))-F(x/g) for x,y in ES]); 
    be=(np.log(q(1.02))-np.log(q(.98)))/.04
    def mod(p):
        g,a=p[6],p[7]; hh=np.exp(-(tm-20)/T); hh=hh-hh[-1]; c=np.array([np.interp(g,G,CG[:,k]) for k in range(6)]); r=p[:6,None]*R*(1+be[:,None]*a*hh); return r+c[:,None]*w
    s=n.sum(1)/R.sum(1); fr=[0,1,2,3,4,5]+([6] if 'g' in mode else [])+([7] if 'a' in mode else []); fr=[f for f in fr if f>5 or f in es]
    def full(x): p=np.r_[s,1.,0.]; p[fr]=x; return p
    f=lambda x:((n-mod(full(x)))/np.sqrt(v+full(x)[:6,None]**2*Rv))[es].ravel()
    o=least_squares(f,np.r_[s,1.,0.][fr],x_scale=np.r_[s*.01,.01,.01][fr],diff_step=1e-3); C=np.linalg.pinv(o.jac.T@o.jac); p=full(o.x); e=np.zeros(8); e[fr]=np.sqrt(np.diag(C)); 
    return p,e,(o.fun**2).sum(),len(o.fun)-len(fr),be,o.fun.reshape(len(es),-1)
if __name__=='__main__':
    for i in range(8):
        r={m:go(i,m) for m in('','g','a','ga')}; p,e=r['ga'][:2]; print(N[i],'chi2 none/g/a/both',[round(r[m][2]) for m in r],'ndf',r[''][3],f"| g only {r['g'][0][6]:.3f}+-{r['g'][1][6]:.3f} a only {100*r['a'][0][7]:+.1f}+-{100*r['a'][1][7]:.1f} % | both g {p[6]:.3f}+-{e[6]:.3f} a {100*p[7]:+.2f}+-{100*e[7]:.2f} %",'beta',r[''][4].round(1) if i in(0,4) else '')
    for T in(10,20,40,80): r=go(4,'ga',T); print('C1 T',T,round(r[2]),r[0][6:].round(3),r[1][6:].round(3))
    r=go(4,'ga'); print(r[5].round(1)); 
    for es in((0,1,2),(3,4,5),(1,2,3,4)): r=go(4,'ga',es=es); print('C1 ranges',es,round(r[2]),r[3],r[0][6:].round(3),r[1][6:].round(3))
