"""calc.py -- simple cross-section curves against energy, relative to a 3He target that is black (2.44e6 absorbed of 5.33e6), and the secondary-reaction estimates"""
import numpy as np
E=np.array([.0022,.005,.0253,.1,.5,1,2,5,10.]); v=np.sqrt(E/.0253); s3=5333/v; s10=3837/v
n3=.0627/3.016*.6022; n10=2.52/55.255*.6022*4*.199
print('E eV        ',E); print('3He tau 5 cm',(n3*s3*5).round(1)); print('B4C tau     ',(n10*s10*.25).round(2)); T=np.exp(-n10*s10*.25-2.52/55.255*.6022*26.5*.25); print('B4C transmitted',T.round(4))
c=26.5/(4*.199*s10); print('B4C reflected ',(0.153*c).round(4)); print('B4C reflected neutrons per pulse if whole flux at E',(5.33e6*.153*c).round(0))
print('\n--- secondary reactions, orders of magnitude (needed: 243 triggers per pulse; best trigger chance per hard gamma from the capsule region ~1.5e-3, per hard electron 0.09)')
N3=2.44e6; NB=5.06e6
def out(n,r,eps,t): print(f'{n:78s} {r:9.2e} per pulse -> triggers {r*eps:8.1e}   {t}')
n3cm=.0627/3.016*6.022e23
out('3He(n,g)4He, 20.6 MeV, 55 ub / 5333 b',N3*55e-6/5333,.01,'')
out('elastic scattering on 3He (6 b) that stays unabsorbed: neutrons, not gammas',N3*6/5333*4,1.5e-3*0,'~1e4 neutrons, 2 % of the 6e5 from CFRP')
out('t(191 keV)+3He -> d+4He / n+p+4He, sigma < 10 mb, range 60 um',N3*n3cm*6e-3*10e-27,.01,'neutrons and d, no gammas')
out('p(573 keV)+3He, no capture gamma (5Li unbound)',N3*n3cm*4e-2*1e-32,.01,'')
out('p(573 keV) + 27Al(p,g)28Si, only within one range of the wall (0.4 mm / 10 mm = 8 %), Y ~ 3e-10',N3*.08*3e-10,1.5e-3,'Q 11.6 MeV')
out('p + 12C, 13C (p,g): protons do not reach the CFRP through the Al',0,1.5e-3,'')
out('t + 27Al: Coulomb barrier 4 MeV, 191 keV',N3*.02*1e-15,1.5e-3,'')
out('10B(a,p g)13C + 10B(a,n), 1.47 MeV alpha in B4C, thick yield ~ 1e-8',NB*1e-8,1.5e-3,'3.1-3.9 MeV gammas')
out('11B(a,n)14N, thick yield ~ 3e-8',NB*3e-8,1.5e-3,'neutrons')
out('10B(n,g)11B, 0.4 b / 3837 b, 11.4 MeV cascades',NB*.4/3837,1.5e-3,'')
out('external + internal bremsstrahlung above 4 MeV: no source electrons above 0.77 MeV (3He) / 0.31 MeV (B4C)',0,1,'')
import math
r478=5400.*2  # singles .15-.31 MeV in 8 bars at the peak octave-half, per pulse
rate=8000/8/1.9e-3; 
for m in (0.02,): 
    mu=rate*m*1e-6; print(f'478 keV pile-up: {rate:.1e} Hz per bar at the peak (measured), mean {mu:.3f} in 20 ns; 12 needed for 3.2 MeV: Poisson {mu**12/math.factorial(12):.0e}')
