"""mu_fit.py -- stopped cosmic muons: delayed pulse in the same counter, beam-off windows (5897 s) ; unbinned fit N exp(-g/tau) + flat"""
import numpy as np; from scipy.optimize import minimize
z=np.load('mu_pairs.npz'); P=z['P']
def fit(g,lo,hi,free=True):
    g=g[(g>lo)&(g<hi)]/1e3; a,b=lo/1e3,hi/1e3; n=len(g)
    def nll(p):
        t,f=p
        if t<.2 or not 0<f<1: return 1e12
        return -np.log(f*np.exp(-(g-a)/t)/(t*(1-np.exp(-(b-a)/t)))+(1-f)/(b-a)).sum()
    o=min((minimize(nll,[t,f],method='Nelder-Mead') for t in(1.5,2.5) for f in(.2,.8)),key=lambda o:o.fun); h=.03; H=np.zeros((2,2)); d=np.diag([h,min(.01,o.x[1]/9,(1-o.x[1])/9)]); F=lambda x:nll(x)
    for i in range(2):
        for j in range(2): H[i,j]=(F(o.x+d[i]+d[j])-F(o.x+d[i]-d[j])-F(o.x-d[i]+d[j])+F(o.x-d[i]-d[j]))/(4*d[i,i]*d[j,j])
    C=np.linalg.inv(H); return o.x[0],C[0,0]**.5,o.x[1]*n,n,(1-o.x[1])*n/(b-a)
if __name__=='__main__':
    for lab,s in(('PSS',P[:,0]<8),('LIQ',P[:,0]>=8),('both',P[:,0]>0)):
        for a1,a2 in((60,200),(100,150),(100,200),(150,150),(150,200),(200,200),(200,300)):
            for lo in((600,1000,1500) if lab!='PSS' else (400,600,1000)):
                q=s&(P[:,3]>=a1)&(P[:,4]>=a2); r=fit(P[q,2],lo,45000); print(lab,a1,a2,'from',lo,'ns  tau %.3f +- %.3f us  decays %.0f of %d  flat %.2f/us'%r)
