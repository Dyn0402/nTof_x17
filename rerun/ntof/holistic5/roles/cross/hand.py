"""hand.py -- one case against Highland: 6-7 MeV electrons at the entry chamber, kink between the first step in the entry gap and the first step in the exit gap, lines 60-200 mm from the capsule (air only). Material by hand from the geometry printout."""
from xs import *
J=pd.read_parquet('cache/sim.parquet'); J=J[(J.part=='in')&(J.vax>60)&(J.vax<200)&~J.odd]
# cm / X0[cm]: cathode Cu 9 um, kapton 50 um, Mylar window 60 um, Al .2 um twice (entry and exit); air path 2 x (239.6-35.1) mm; Ar/iC4H10 90/10 at .948 bar: drift gap of the entry arm (27.7-29.1 mm) + 2 window gaps (7.3, 5.9 mm)
x=2*(9e-4/1.436+50e-4/28.57+60e-4/28.54+.2e-4/8.897)+2*20.45/30390*.95+(2.84+1.32)/(1/(1.647e-3)*1/( .749/19.55+ .251*0+.251/45.2))
print('x/X0 by hand %.5f'%x); hl=lambda p,b,X:13.6/(b*p)*np.sqrt(X)*(1+.038*np.log(X/b**2))
for lo,hi in ((4,5),(6,7),(8,10)):
    q=J[(J.ke_in>lo)&(J.ke_in<hi)]; k=[]
    for c in 'xy': a=q[f'p{c}1']/q.pz1-q[f'p{c}2']/q.pz2; k.append(a.to_numpy())
    k=np.abs(np.concatenate(k)); T=q.ke_in.mean(); p=np.sqrt(T*T+2*T*.511); sec=np.sqrt(1+q.tx1**2+q.ty1**2).mean(); s=np.percentile(k,68.27); w=np.percentile(k,95.45)/2; print(f'{lo}-{hi} MeV n={len(q)} Geant4 68% {1e3*s:.1f} mrad, 95%/2 {1e3*w:.1f}; Highland {1e3*hl(p,p/(T+.511),x*sec)*sec:.1f} mrad (slanted path {sec:.3f})')
