"""endp.py -- end points: plastic singles against plastic and plastic+wall energy of the triggers (outward: +0.9 MeV in the 2 mm plate for a crossing electron), per bar, 2-12 ms minus 12B; energy scale = hydrogen step (1.99 MeV) and 478 keV step (0.311) """
from topo import *; import contextlib
WM=dict(A=85.,B=122.,C=120.,D=125.); EE=np.arange(3.,10.1,.5); print('MeV',EE[:-1])
def step(c,k):   # position of the hydrogen step and the 0.311 step: steepest fall of dN/dlnA
    P,H,Q,TE,AE=X[c]; i,j=np.searchsorted(TE,[3.9,12]); h=H[k][:,i:j].sum((0,1)); y=np.log(np.maximum(h,1)); d=np.diff(y); A=np.sqrt(AE[1:-1]*AE[1:-1]); m=MV[k]*g[c,k][1]
    out=[]
    for e in(.311,1.99,7.45):
        s=(A>e*m*.75)&(A<e*m*1.35); w=np.clip(-d[s],0,None)**2; out.append(np.exp((np.log(A[s])*w).sum()/w.sum()))
    return np.array(out)
for c in('B4C','3He','3He prod'):
    for k in MV: x=step(c,k); print(c,k,'steps mV',x.round(1),'mV/MeV at .311, 1.99, 7.45:',(x/[.311,1.99,7.45]).round(1))
for c in('3He','B4C','3He prod'):
    P,H,Q,TE,AE=X[c]; i,j=np.searchsorted(TE,[2,12])
    for a in range(4):
        q,e,w,m,_=trig(P,c,a,0); zq,ze,zw,_,_=trig(P,c,a,60); k=(q['t']>TE[i])&(q['t']<TE[j]); z=(zq['t']>TE[i])&(zq['t']<TE[j]); t=e+w/WM[ARM[a]]; zt=ze+zw/WM[ARM[a]]
        si=sum(np.diff(cum(H[f'PSS{ARM[a]}{b}'][:,i:j].sum((0,1)),AE/(MV[f'PSS{ARM[a]}{b}']*g[c,f'PSS{ARM[a]}{b}'][1]),EE)) for b in(1,2))/Q.sum()
        print(c,ARM[a],'singles',si.round(2)); print('      trig Epl',((np.histogram(e[k],EE)[0]-np.histogram(ze[z],EE)[0])/Q.sum()).round(2)); print('   trig Epl+Ew',((np.histogram(t[k],EE)[0]-np.histogram(zt[z],EE)[0])/Q.sum()).round(2))
