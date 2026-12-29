"""joint.py -- three targets together, 1-2.5 MeV, 3.6-20 ms (and 1-20): is one hall factor enough, or a common factor of time? P free per target."""
import os
exec(open('/media/ucla/work/ntof_pass2/holistic5/slow/wfit.py').read().split("if __name__")[0]); os.chdir('/media/ucla/work/ntof_pass2/holistic5/ref5a')
from scipy.optimize import minimize
tc=np.sqrt(T[:-1]*T[1:]); mon=np.interp(np.log(tc),np.log([4.2,5.9,7.9,9.9,12.4,15.4,18.4]),[1.055,1.027,.973,.945,.923,.90,.90]); K=dict(none=.84,B4C=.83,**{'3He':.97}); X_={}
for p in PERS:
    a,b=D(p,'soft'),D(p,'step'); O=split(p,1.); g=[(O['soft'][i]+O['step'][i]).sum(1) for i in(0,1)]; X_[p]=(a[0]+b[0],a[1]+b[1],a[2]+b[2],a[3]+b[3],g[0]*K[p],g[1]*K[p]**2)
def chi(par,m,sh,q,full=False):
    c=0;out={}
    for i,p in enumerate(PERS):
        d,v,e,ve,g,vg=X_[p]; P=par[i]; f=(mon if sh else np.ones(9)); z=np.ones(9)
        if m=='W common': w=par[3]
        elif m=='W/P common': w=P*par[3]
        elif m=='W per target': w=par[3+i]
        elif m=='tilt common': w=P; z=(tc/7.5)**par[3]
        elif m=='P only': w=P
        elif m=='tilt direct, W=1': w=1.; z=np.array([(tc/7.5)**par[3],np.ones(9)])
        z=np.ones((2,9))*z; M=(P*g[0]*z[0]+w*g[1]*z[1])*f+e; V=v+(.03*d)**2+ve+(P*z[0]*f)**2*vg[0]+(w*z[1]*f)**2*vg[1]; c+=((d-M)**2/V)[q].sum(); out[p]=d/M
    return out if full else c
for q,qn in((slice(3,9),'3.6-20'),(slice(0,9),'1-20')):
    for sh in(0,1):
        for m,n in(('P only',0),('W common',1),('W/P common',1),('W per target',3),('tilt common',1),('tilt direct, W=1',1)):
            r=min((minimize(chi,[1.6,2.,1.6]+[s]*n,args=(m,sh,q),method='Nelder-Mead',options=dict(maxiter=8000,fatol=1e-5,xatol=1e-5)) for s in(.6,-.3)),key=lambda r:r.fun); print(f'{qn:7} beam shape {sh} {m:18} chi2 {r.fun:6.1f} / {3*(q.stop-q.start)-3-n}  par',r.x.round(2))
o=lambda P,W:{p:(P*X_[p][4][0]+W*X_[p][4][1]+X_[p][2]) for p in PERS}
for W in(1,.5,.3):
    a,b=o(1.6,1.6),o(1.6,1.6*W); r={p:b[p]/a[p] for p in PERS}; f=lambda x,y:(r[x][8]/r[y][8])/(r[x][4]/r[y][4]); print('hall factor',W,'predicted change of double ratios 5-7 -> 14-20 ms: 3He/none %.2f  B4C/none %.2f  3He/B4C %.2f'%(f('3He','none'),f('B4C','none'),f('3He','B4C')))
for x,y in(('3He','none'),('B4C','none'),('3He','B4C')):
    R=lambda p:X_[p][0]/(X_[p][4].sum(0)+X_[p][2]); E=lambda p:np.sqrt(X_[p][1]/X_[p][0]**2+(X_[p][5].sum(0)+X_[p][3])/(X_[p][4].sum(0)+X_[p][2])**2); z=(R(x)[8]/R(y)[8])/(R(x)[4]/R(y)[4]); print('seen',x,y,round(z,2),'+-',round(z*np.sqrt(sum(E(p)[i]**2 for p in(x,y) for i in(4,8))),2))
