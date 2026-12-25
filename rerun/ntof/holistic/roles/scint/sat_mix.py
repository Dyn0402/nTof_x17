"""sat.py with a share FR of 12B born in the plastic (calo: 14 +- 3 %) added to the capsule 12B. -> mix_<FR>.csv"""
import glob,sys; FR=float(sys.argv[1])
"""Plastic response with compression: mV = k E / (1 + E/Es). Joint fit of k, 1/Es, resolution on 12B electrons, 1.1 edge - 11 MeV. -> plastic_response.csv, fig_plastic_12B.png"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
src=open('escale.py').read(); i=src.index("for ai,a in enumerate('ABCD'):"); exec(src[:i])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; fig,ax=(0,0)
SP=pd.concat([pd.read_parquet(f) for f in glob.glob('../calo/sim/spl*.parquet')]); SP['A']=SP.arm.map({0:3,1:1,2:0,3:2})
K0=dict(A1=39.7,A2=41,B1=78,B2=58.4,C1=76,C2=63,D1=49,D2=63); R=[]
for ai,a in enumerate('ABCD'):
    d=D[D.arm==ai]; W=d[['s0','s1','s2','s3']].to_numpy(); ew=np.array([EW[a,g] for g in(1,2,3,4)]); d=d[(W>1.15*ew).any(1)]; s=S[S.A==ai]; G=s[['g0','g1','g2','g3']].to_numpy(); s=s[G.max(1)>.36]; q=O[O['a']==ai]; q=q[q['w']>1.15*ew.min()]
    for bar,e1,e2 in((1,'pL','pR'),(2,'pR','pL')):
        n=f'{a}{bar}'; p=d[f'p{bar}'].to_numpy(); m=p/K0[n]>d[f'p{3-bar}'].to_numpy()/K0[f'{a}{3-bar}']; x=p[m]; o=q['p'][q['bar']==bar]; e=s.loc[s[e1]>s[e2],e1].to_numpy(); q0=SP[(SP.A==ai)&(SP[['g0','g1','g2','g3']].max(axis=1)>.36)]; ep=q0.loc[q0[e1]>q0[e2],e1].to_numpy(); u=EP[a,bar]/K0[n]; ns=(e>u).sum(); np_=(ep>u).sum(); m2=int(FR/(1-FR)*ns); e=np.r_[e,rng.choice(ep,int(round(m2*len(ep)/max(np_,1))))] if FR else e; z=np.random.default_rng(5).normal(size=(6,len(e))); lo=1.1*EP[a,bar]
        b=np.exp(np.linspace(np.log(lo),np.log(9*K0[n]),46)); h=np.histogram(x,b)[0].astype(float); ho=np.histogram(o,b)[0]*fo; y=h-ho; v=h+ho*fo+1
        def mod(t):
            E=np.maximum(e+z*abs(t[2])*np.sqrt(e*3.4),0).ravel(); mv=t[0]*K0[n]*E/(1+E*t[1]); g=np.histogram(mv,b)[0]/6.; vm=g/6+.5; A=(y*g/v).sum()/(g*g/v).sum(); return A,g
        def c2(t):
            if not(.6<t[0]<1.8) or not(-.03<t[1]<.12) or abs(t[2])>.4: return 1e9
            A,g=mod(t); return ((y-A*g)**2/(v+A*A*g*(1+1/6.))).sum()+((abs(t[2])-.15)/.05)**2
        best=min((minimize(c2,[s0,t0,.14],method='Nelder-Mead',options=dict(xatol=1e-3,fatol=.05,maxiter=400)) for s0 in(1.,1.1) for t0 in(.003,.03)),key=lambda r:r.fun); t=best.x; A,g=mod(t); k=t[0]*K0[n]
        inv=lambda mv:mv/k/(1-mv/k*t[1]) 
        # error of the edge in MeV: scan t0 with t1 free
        ee=0
        R.append(dict(bar=n,k0=k,invEs=t[1],res=abs(t[2]),chi2=best.fun,ndf=42,norm=A,n=len(x),edge_mV=EP[a,bar],edge_MeV=inv(EP[a,bar]),edge_err=ee,mV_at_4MeV=k*4/(1+4*t[1]),muon_mV_per_MeV=KP.get(n),edge_MeV_muon=EP[a,bar]/KP[n])); print(R[-1],flush=True)
R=pd.DataFrame(R); R.to_csv(f'mix_{int(100*FR)}.csv',index=False); print(R[['bar','k0','invEs','res','chi2','edge_MeV']].round(3).to_string())
