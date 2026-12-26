"""lines2.py -- simulated lines with a PHYSICAL width (a = 0.05 or 0.08 constant term + 26 eV term) + falling exponential + flat, scale k scanned; m 0.20-2.15. Compare a free up to 0.30 (what lines.py used)."""
from refcommon import *; import bump_test as b; from scipy.stats import chi2
e=np.arange(.2,2.1501,.05); x=(e[1:]+e[:-1])/2; S=b.S; K=b.K; SU=['Cr K','Fe K','Ni K','Cu K']
def tm(cols,k,a): w=S[cols].sum(axis=1).to_numpy(); s=np.sqrt(.14**2/K+a*a)*K*k/5.71; return b.n01((w[:,None]*np.exp(-.5*((x-K[:,None]*k/5.71)/s[:,None])**2)/s[:,None]).sum(0))
d=pool(); d=d[d.good&d.mu]; KS=np.arange(.7,1.121,.02)
for l,c in(('A1',d.S=='A1'),('A2',d.S=='A2'),('lowA',d.S=='lowA'),('lowB',d.S=='lowB'),('low',d.S.str.startswith('low'))):
    h=np.histogram(d.mb[c],e)[0].astype(float)
    for a in(.05,.08,.15,.30):
        R=[]
        for k in KS:
            B=(np.inf,)
            for t in(.2,.45,1.,5.):
                C=np.array([tm(['Ar K'],k,a),tm(SU,k,a),b.n01(np.exp(-x/t)),np.ones(len(x))/len(x)]); q=np.full(4,h.sum()/4)
                for _ in range(300): q=q*(C@(h/np.maximum(q@C,1e-12)))
                v=b.dev(q@C,h)
                if v<B[0]: B=(v,q)
            R.append(B)
        v=np.array([r[0] for r in R]); j=v.argmin(); ok=KS[v<v[j]+1]; q=R[j][1]; print(f'{l:5s} a={a:.2f} dev {v[j]:.1f}/{len(x)-6} k={KS[j]:.2f} [{ok.min():.2f},{ok.max():.2f}] argon m={KS[j]*2.96/5.71:.3f} N_Ar {q[0]:.0f} N_steel+Cu {q[1]:.0f} smooth {q[2]+q[3]:.0f}')
