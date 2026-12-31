"""hand check of the production: knock-on electrons (Moller) above T made by a 12B beta on its way out of the fibre wrap; radiation length table of what lies in front of the gas"""
import numpy as np
me=.511
def moller(T0,Tc):  # cm2/g for Z/A=.5 : integral of dsigma/dT from Tc to T0/2
    g=T0/me+1; b2=1-1/g**2; e=np.linspace(Tc/T0,.5,4000); f=1/e**2+1/(1-e)**2+((g-1)/g)**2-(2*g-1)/g**2/(e*(1-e)); return .1536/b2*.5*2*np.trapezoid(f,e)/T0/2   # .1536 = 2 pi r_e^2 m c^2 N_A [MeV cm2/g] ; Z/A=.5 ; 
Q=13.369; T=np.linspace(.05,Q-.01,600); E=T+me; p=np.sqrt(E*E-me*me); S=p*E*(Q-T)**2; S/=S.sum(); k=T>2
for Tc in (.3,.5,.7,1.): print('knock-on >%.1f MeV per g/cm2, mean over 12B betas above 2 MeV: %.4f ; per decay and mm of fibre (1.55 g/cm3): %.5f'%(Tc,(S[k]*np.array([moller(t,Tc) for t in T[k]])).sum()/S[k].sum(),(S[k]*np.array([moller(t,Tc) for t in T[k]])).sum()*.155))
L=[('air 187 mm',18.7*1.2e-3,36.6),('Mylar window 60 um',.006*1.39,39.95),('Al .2 um',2e-5*2.7,24.0),('gas 8.3 + 13 mm',2.13*1.65e-3,20.5),('Kapton 50 um',.005*1.42,40.6),('Cu 9 um',9e-4*8.96,12.86)]
t=sum(g/x for _,g,x in L); print('item, mg/cm2, % X0, share')
for n,g,x in L: print('%-20s %.2f %.4f %.0f %%'%(n,g*1e3,100*g/x,100*g/x/t))
print('sum %.3f %% X0'%(100*t))
for ke in (.5,.7,1.,1.5,3.): 
    b=ke*(ke+2*me)/(ke+me); print(ke,'MeV: Highland angle per view %.0f mrad'%(13.6/b*np.sqrt(t)*(1+.038*np.log(t))*1e3))
