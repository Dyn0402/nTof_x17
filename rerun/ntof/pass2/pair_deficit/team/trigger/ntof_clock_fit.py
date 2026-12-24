import numpy as np
from scipy.optimize import minimize
z=np.load('ntofclock_224640.npz'); X=z['X']; nb=int(z['nb']); t=X[:,0]; print('bunches',nb,'hits',len(t),'tmax',t.max())
B=np.arange(5,100,5.); h=np.histogram(t,B)[0]; print([(int(b),int(round(n/nb/5e-3))) for b,n in zip(B,h)],'Hz')
tmax=min(np.floor(t.max()),95.)-1
for t0 in (30,35,40,45):
    x=t[(t>=t0)&(t<tmax)]
    for lab,K in (('cosmic 25 Hz',.025),('cosmic 15',.015),('cosmic 35',.035),('cosmic free',None)):
        f=lambda p:(lambda b,tau,c: nb*(b*tau*(1-np.exp(-(tmax-t0)/tau))+c*(tmax-t0))-np.log(np.maximum(nb*(b*np.exp(-(x-t0)/tau)+c),1e-9)).sum())(np.exp(p[0]),np.exp(p[1]),K if K is not None else np.exp(p[2]))
        p0=[0,3.4]+([] if K is not None else [-3.7]); r=minimize(f,p0,method='Nelder-Mead',options=dict(maxiter=4000,xatol=1e-5,fatol=1e-4)); tau=np.exp(r.x[1])
        g=np.linspace(tau*.6,tau*1.8,241); L=[]
        if K is not None:
            for q in g: L.append(min(f([b,np.log(q)]) for b in r.x[0]+np.linspace(-.2,.2,41)))
            L=np.array(L)-r.fun; ok=g[L<.5]; e=(ok.max()-ok.min())/2
        else: e=np.nan
        print(t0,lab,f'tau={tau:.1f}+-{e:.1f} ms n={len(x)}',f'c={np.exp(r.x[2])*1e3:.0f} Hz' if K is None else '')
