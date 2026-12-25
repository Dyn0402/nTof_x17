"""Response per bar from 12B: P_obs = f E/(1+c E), sigma = r sqrt(E*3.455) (+) , fitted to late (>=40 ms) triggers minus cosmics with the 12B simulation (moved pose + drawn).  Bars of the data spectrum in MeV (muon anchor K)."""
from lib import *
from scipy.optimize import minimize
import os
S=pd.concat([sim(t)[0] for t in ('b12m','b12d') if glob.glob(f'sim/{t}_*.parquet')],ignore_index=True); D=pd.read_parquet('late40.parquet'); c=add(data(OFF)); c=c[c.hw]
g=np.random.default_rng(5); cuts=S[['E0','E1','E2','E3']].max(axis=1)>=.32; R=[]; e=np.r_[np.arange(3.3,7,.3),7.2,7.7,8.3,9,10,11.5,13.4]
COS={0:.0505,1:.054,2:.054,3:.05}
for a in range(4):
    for b in (1,2):
        d=D[(D.arm==a)&(D.bar==b)&(D.Wm>=.32)]; k=c[(c.arm==a)&(c.bar==b)&(c.Wm>=.32)]; lo=3.3 if a!=1 else 3.6
        ee=e[e>=lo-.01]; h0=np.histogram(d.P,ee)[0].astype(float); ch=np.histogram(k.P,ee)[0]*COS[a]*(D.arm==a).sum()/(c.arm==a).sum(); h=h0-ch; v=h0+(.02*h)**2+(.15*ch)**2
        m=(S.arm==a)&cuts; T=S.loc[m,['T1','T2']].to_numpy(); own,oth=T[:,b-1],T[:,2-b]; z=g.normal(size=len(own)); z2=g.normal(size=len(own)); m2=own>1.5; own,oth,z,z2=own[m2],oth[m2],z[m2],z2[m2]
        def mod(p,ed=ee):
            f,r,q=p; x=f*own/(1+q*own); x=x+z*abs(r)*np.sqrt(own*3.455)*f; w=1/(1+np.exp(-(x-oth*f)/.1)); return np.histogram(x,ed,weights=w)[0]
        def chi(p):
            if not(0<=p[1]<.4 and -.03<=p[2]<.15): return 1e6
            s=mod(p); N=(h*s/v).sum()/(s*s/v).sum(); s2=v+N*N*s; N=(h*s/s2).sum()/(s*s/s2).sum(); return (((h-N*s)**2)/s2).sum()
        best=None
        for f0 in (.95,1.15,1.35):
            for q0 in (0.,.04):
                o=minimize(chi,[f0,.15,q0],method='Nelder-Mead',options=dict(xatol=1e-3,fatol=.05,maxiter=400,initial_simplex=[[f0,.15,q0],[f0*1.1,.15,q0],[f0,.22,q0],[f0,.15,q0+.03]])); best=o if best is None or o.fun<best.fun else best
        o0=min((minimize(lambda p:chi([p[0],p[1],0]),[f0,.15],method='Nelder-Mead') for f0 in(.95,1.1,1.3)),key=lambda o:o.fun)
        # error on f at 4.5 MeV (profile, f with q=best shape): scan
        fs=np.linspace(.9,1.1,21)*best.x[0]; cs=[minimize(lambda p:chi([fx,p[0],p[1]]),best.x[1:],method='Nelder-Mead').fun for fx in fs]; ok=fs[np.array(cs)<best.fun+max(1,best.fun/(len(ee)-4))]
        f,r,q=best.x; eff=lambda E:f/(1+q*E); s=mod(best.x); N=(h*s/v).sum()/(s*s/v).sum()
        R.append(dict(arm=ARM[a],bar=b,f=f,f_lo=ok.min(),f_hi=ok.max(),r=r,c=q,chi2=best.fun,ndf=len(ee)-5,f_lin=o0.x[0],r_lin=o0.x[1],chi2_lin=o0.fun,scale_4p5=eff(4.5),scale_8=eff(8.),n=int(h.sum()),nsim=int(s.sum()),mV_per_MeV_4p5=eff(4.5)*K[a,b-1])); np.save(f'q1b_{ARM[a]}{b}.npy',np.stack([ee[:-1],ee[1:],h,np.sqrt(h0),N*s,N*np.sqrt(s),ch]))
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('b12_response.csv',index=False)
