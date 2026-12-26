"""bump_test.py -- C2: is there structure above m = 0.65?  (a) range 0.65-2.15: falling exponential (+flat) against + steel/Cu template or + free Gaussian, toys.
(b) no-assumption check: under ANY falling density the counts per unit m in 1.0-1.5 cannot exceed those in 0.75-1.0; one-sided binomial.  Per sample, muon / no-muon."""
from refcommon import *
S=pd.read_csv(os.path.dirname(os.path.abspath(__file__))+'/../geant/tables/spectrum_true.csv'); K=S.keV.to_numpy()
def lines(cols,k,x): w=S[cols].sum(axis=1).to_numpy(); s=np.sqrt((.14**2/K+.05**2))*K*k; return (w[:,None]*np.exp(-.5*((x-K[:,None]*k)/s[:,None])**2)/s[:,None]).sum(0)
e2=np.arange(.65,2.1501,.05); x2=(e2[1:]+e2[:-1])/2; n01=lambda y:y/y.sum()
T=n01(lines(['Cr K','Fe K','Ni K','Cu K'],.455/2.96,x2))
def dev(y,h): y=np.maximum(y,1e-9); return 2*(y-h+np.where(h>0,h*np.log(np.maximum(h,1e-9)/y),0)).sum()
GR=[(m,s) for m in np.arange(.85,1.56,.05) for s in(.05,.1,.15,.2)]; GT=[n01(np.exp(-.5*((x2-m)/s)**2)) for m,s in GR]
def fit(h,comps,flat):
    """min over slope grid of non-negative mixture (EM) exp + flat + comps"""
    B=(np.inf,)
    for t in(.2,.3,.45,.7,1.2,5.):
        C=np.array([n01(np.exp(-x2/t))]+([np.ones(len(x2))/len(x2)] if flat else [])+comps); a=np.full(len(C),h.sum()/len(C))
        if len(C)>1:
            for _ in range(60): a=a*(C@(h/np.maximum(a@C,1e-12)))
        v=dev(a@C,h)
        if v<B[0]: B=(v,a,C,t)
    return B
if __name__=='__main__':
    d=pool(); d=d[d.good]; rng=np.random.default_rng(4); R=[]
    for l,c in(('mu',d.mu),('none',d.r_mu.isna())):
        for s in SM+['low','A1A2']:
            m=d[c&(d.S.str.startswith('low') if s=='low' else d.S.isin(['A1','A2']) if s=='A1A2' else d.S==s)].mb; h=np.histogram(m,e2)[0].astype(float); o=dict(cls=l,s=s,n=h.sum())
            a,b=((m>=.75)&(m<1)).sum(),((m>=1)&(m<1.5)).sum(); from scipy.stats import binom; o|=dict(n75_100=a,n100_150=b,p_any_falling=binom.sf(b-1,a+b,2/3))
            for flat in(False,True):
                r0=fit(h,[],flat); r1=fit(h,[T],flat); y=r0[1]@r0[2]; f=min(fit(h,[g],flat)[0] for g in GT[::3]); t1=r0[0]-r1[0]; tf=r0[0]-f; q=[]; qf=[]
                for i in range(200):
                    z=rng.poisson(y).astype(float); u=fit(z,[],flat)[0]; q.append(u-fit(z,[T],flat)[0]); 
                    if s in('low','lowA','lowB') and i<60: qf.append(u-min(fit(z,[g],flat)[0] for g in GT[::3]))
                k='flat' if flat else 'exp'; o|={f'{k}_dev':r0[0],f'{k}_dT':t1,f'{k}_p':(np.sum(np.array(q)>=t1)+1)/201,f'{k}_Nlines':r1[1][-1],f'{k}_dTfree':tf,f'{k}_pfree':(np.sum(np.array(qf)>=tf)+1)/(len(qf)+1) if qf else np.nan}
            R.append(o)
    R=pd.DataFrame(R); R.to_csv(O+'bump_test.csv',index=False); print(R.round(3).T.to_string())
