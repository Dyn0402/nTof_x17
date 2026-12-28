"""lr.py -- likelihood ratio of 'ratio 1' to a larger ratio, with the error growing with the ratio (counting and no-target error constant, normalisation error proportional), own error of the capsule number 0, 15 or 22 %, prediction error 15 % common -> h/lr.csv"""
import numpy as np,pandas as pd
F=pd.read_csv('h/final4.csv'); g=np.random.default_rng(1); n=400000; k=np.exp(g.normal(0,.15,n)); z=g.normal(size=n); O=[]
G=[np.fromfile(f'h/sim/{t}_light.f32','f4').reshape(-1,29) for t in('Gw','Gn')]; c=[(x[:,[17,20,23,26]]>.15).sum() for x in G]; print('478 keV wall hits > 0.15 MeV with, without',c,'factor %.3f +- %.3f'%(c[1]/c[0],c[1]/c[0]*(1/c[0]+1/c[1])**.5))
for i in(0,1,3):
    r=F.iloc[i]; m=r.fast/r.pred; b=r.b11/r.pred; sm=np.sqrt(.055**2+.075**2+.03**2); st=r.e_fast/r.pred; sa=np.sqrt(max(st**2-(sm*(m+b))**2,.05**2)); L=lambda mu:np.mean(np.exp(-.5*(m-mu)**2/(sa**2+(sm*(mu+b))**2))/np.sqrt(sa**2+(sm*(mu+b))**2))
    for h in(1.97,1.50):
        for own in(0,.15,.22): O.append(dict(case=r.case[:44],other=h,own=own,LR=L(k)/L(h*np.exp(own*z))))
O=pd.DataFrame(O); O.to_csv('h/lr.csv',index=False); print(O.pivot(index=['case','other'],columns='own',values='LR').round(2).to_string())
