"""moller.py -- analytic Moller cross section above a cut against Geant4 (sim/xs.csv, option4), and expected number of knock-on electrons."""
import pandas as pd,numpy as np
d=pd.read_csv('sim/xs.csv'); me=.51099895; re2=2.8179403e-13**2
def sig(T,c):
    if c>=T/2: return 0.
    g=T/me+1; b2=1-1/g**2; e=np.linspace(np.log(c/T),np.log(.5),20001); x=np.exp(e); f=1/x**2+1/(1-x)**2+((g-1)/g)**2-(2*g-1)/g**2/(x*(1-x)); y=f*x
    return 2*np.pi*re2*me/(b2*T)*np.sum((y[1:]+y[:-1])/2*np.diff(e))
d['moller']=[sig(T,c)*n for T,c,n in zip(d.T_MeV,d.cut_MeV,d.electrons_per_cm3)]; d['g4_over_moller']=d.sigma_per_cm/d.moller; d.to_csv('moller.csv',index=False); print(d.pivot_table(index=['material','T_MeV'],columns='cut_MeV',values='g4_over_moller').round(4).to_string())
q=d[(d.T_MeV==6)&(d.cut_MeV.isin([.1,.3,1.]))].copy(); L={'CFRP_cap':.09,'G4_KAPTON':.005,'G4_Al':.05,'G4_AIR':20.}; q['L_cm']=q.material.map(L); q['n_delta_%']=100*q.sigma_per_cm*q.L_cm; print(q[['material','cut_MeV','L_cm','n_delta_%']].round(3).to_string())
