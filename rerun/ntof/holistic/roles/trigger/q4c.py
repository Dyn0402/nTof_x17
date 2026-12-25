"""q4c.py -- opposite-arm triggers: wall-wall time difference = two crossing peaks (through-going, one way or the other) + a simultaneous peak at the middle (two particles from the capsule: the X17 / pair topology). -> q4c.csv, q4c.npz
Offsets between arms are free (centre = middle of the two crossing peaks). Error on the simultaneous share from the fit; the crossing peaks are measured to be asymmetric in height, so they are independent."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
O=pd.read_parquet('tofcal.parquet'); R=[]; S={}
for p in('AC','BD'):
    for lo,hi in((14,25),(25,40),(40,74)):
        x=O[(O.pair==p)&(O.t>=lo)&(O.t<hi)].dw.to_numpy(); x=x[abs(x)<9]; B=1/18
        def nll(v):
            c,h,s,f1,f0,fb=v; f1,f0,fb=abs(f1),abs(f0),abs(fb); q=1-f1-f0-fb
            if q<0 or not .4<s<2.5: return 1e9
            return -np.log(q*norm.pdf(x,c-h,s)+f1*norm.pdf(x,c+h,s)+f0*norm.pdf(x,c,s*1.0)+fb*B).sum()
        b=min((minimize(nll,(np.median(x)+a,2.5,1,.4,f,.02),method='Nelder-Mead',options=dict(maxiter=8000,maxfev=8000,xatol=1e-4,fatol=1e-3)) for a in(-.5,.5) for f in(.02,.15)),key=lambda r:r.fun)
        prof=lambda f:min(minimize(lambda u:nll((u[0],u[1],u[2],u[3],f,u[4])),(*b.x[:4],b.x[5]),method='Nelder-Mead',options=dict(maxiter=4000)).fun for _ in(0,)); f0=abs(b.x[4]); g=np.linspace(0,max(.3,2*f0),31); y=np.array([prof(z) for z in g]); ok=g[y-b.fun<.5]; ul=g[y-b.fun<1.35].max()
        R.append(dict(pair=p,lo=lo,hi=hi,n=len(x),centre=b.x[0],half_sep_ns=b.x[1],sigma=b.x[2],simult=f0,lo68=ok.min(),hi68=ok.max(),ul95=ul,flat=abs(b.x[5]))); S[f'{p}{lo}']=x; S[f'{p}{lo}_fit']=b.x
np.savez('q4c.npz',**S); R=pd.DataFrame(R); R.to_csv('q4c.csv',index=False); print(R.round(3).to_string()); Q=pd.read_csv('q4b.csv')
Q['per_pulse']=Q.net_Hz*7*(Q.hi-Q.lo)*1e-3; Q['pe']=Q.err*7*(Q.hi-Q.lo)*1e-3; Q['opp']=Q.pair.isin(['AC','BD']); print(Q.groupby(['opp','lo']).agg(pp=('per_pulse','sum'),e=('pe',lambda s:(s**2).sum()**.5)).unstack(0).round(5).to_string())
