"""expect.py -- expected short-lived products per nominal pulse: carbon/oxygen/boron/Al areal densities x Ph4 flux x integral int sigma dE/E (literature or rough estimate, stated) -> expect.csv"""
from lib import *; import pandas as pd
v,e=flux(); f=lambda a,b:Nn(a*1e6,b*1e6)/np.log(b/a)
for a,b in((8,20),(10,20),(14,100),(25,100),(100,300)): print(f'phi {a}-{b} MeV per lethargy {f(a,b):.3g}')
A=.6022; C=.66/12.011*A; Cb=2.52*.25*4*0+2.52*.25*12.011/55.25/12.011*A; B11=2.52*.25*4*.801/55.25*A; Oair=1.2e-3*200*.232/16*A; Ocfrp=.74*.06/16*A; Al=.27*2.7/2.7/26.98*A*1.
rows=[('12B  12C(n,p)',C,.036,f(14,100),20.20,13.37,1.),('8Li  12C(n,p a)',C,.002,f(25,100),839.9,13.,.85),('8Li  11B(n,a) in B4C',B11,.028,f(8,20),839.9,13.,.85),('12B  12C(n,p) in B4C',Cb,.036,f(14,100),20.2,13.37,1.),
('16N  16O(n,p) in CFRP resin (6 % O)',Ocfrp,.045,f(10,60),7130,10.42,.5),('16N  16O(n,p) in 2 m of air',Oair,.045,f(10,60),7130,10.42,.03),('13B  13C(n,p)',C*.0107,.03,f(14,100),17.3,13.44,1.),
('11Be 11B(n,p) in B4C',B11,.004,f(12,60),13760,11.5,.8),('9Li  12C(n,x)',C,.0002,f(50,300),178.3,13.6,.9),('8B/9C/12N on C (n -> proton-rich)',C,.0001,f(50,300),770,14.,.9)]
R=pd.DataFrame(rows,columns=['channel','atoms_per_b','int_sigma_dE_E_b','phi','T12_ms','Emax','rel_eff']); R['atoms_per_pulse']=R.atoms_per_b*R.int_sigma_dE_E_b*R.phi; R['trig_per_pulse']=R.atoms_per_pulse*.086*R.rel_eff; R['rate_just_after_Hz']=R.trig_per_pulse/(R.T12_ms/np.log(2)*1e-3)
print(R.round(4).to_string()); R.to_csv(D+'expect.csv',index=False)
print('28Al: captures/pulse 15111 capsule, 29819 elsewhere; activity at 1 pulse/3 s', 15111/3, 44930/3)
