"""3He(n,g) 20.578 MeV photons from the capsule (local Geant4, 4e5): own-arm triggers per photon by plastic energy, against the measured counts above cosmics (et.pkl selection)."""
from topo import *; from et import load3,load,cosm
d,n=simE('gcap'); h=d[d.hw&(d.P>=3.3)&(d.Wm>=.32)]; RAD=5.327e6*.448*55e-6/5333
print('photons',n,'radiative captures/pulse %.4f'%RAD); D,B=load3(); D2,B2=load(); D=pd.concat([D,D2]); NP=(B.q.sum()+B2.q.sum())/7e12; NB=len(B)+len(B2); c,Tc=cosm()
for lo,hi in((8.2,10),(10,12.5),(12.5,16),(13.4,30)):
    k=((h.P>=lo)&(h.P<hi)).sum(); 
    for t0,t1 in((1.5,20),(1.5,79)):
        x=((D.P>=lo)&(D.P<hi)&(D.t>=t0)&(D.t<t1)).sum(); cs=((c.P>=lo)&(c.P<hi)).sum(); cb=cs/Tc*(t1-t0)*NB; s=(x+(cb/cs**.5)**2)**.5; net=x-cb; print(f'{lo}-{hi} MeV {t0}-{t1} ms: data {x} cosmics {cb:.1f} net/pulse {net/NP:.4f}+-{s/NP:.4f} UL95 {(max(net,0)+1.64*s)/NP:.4f}; expected 3He(n,g) {k/n*RAD:.2e}+-{max(k,1)**.5/n*RAD:.1e} (sim {k})')
print('all triggers P>3.3: per photon %.2e'%(len(h)/n))
