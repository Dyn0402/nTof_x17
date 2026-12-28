"""hand.py -- numerical hand estimate: straight neutrons of the EAR2 profile (19.3 m table = room's gun), first interaction absorption only, no scattering. Capsule axis displaced from the beam by the values of run_room.sh."""
import sys,re,numpy as np; exec(open('sim.py').read().split("R='../../room/'")[0].split('"""',2)[2])
import csv,uproot
sr=open('/home/dylan/CLionProjects/MX17_Full_Geant_room/src/DetectorConstruction.cc').read(); arr=lambda nm:np.array([float(x) for x in re.findall(r'(-?[\d.]+)\*mm',re.search(nm+r'\[n(?:Gas|Al)\] = \{(.*?)\};',sr,re.S).group(1))])
zg,rg,zv,ra,rc=[arr(k) for k in('zGas','roGas','zVessel','roAl','roCFRP')]; rw=np.where(rc>0,rc+1.1,0)
E=np.geomspace(5.227e-9*(19.5/.0203)**2,5.227e-9*(19.5/.0010079)**2,400); Em=np.sqrt(E[1:]*E[:-1]); wE=np.diff([N(E[0]*.999999,x) for x in E]); sv=np.sqrt(.0253/Em); print('neutrons per pulse',wE.sum().round(),'mean sigma/sigma0',(wE*sv).sum()/wE.sum())
rng=np.random.default_rng(1); pass
from ear2_beam import beam; x,z,sx,sz=beam.sample(4000,rng,L=float(sys.argv[1]))
def run(bx,bz,ex):  # absorption along y in the capsule, slices of 0.25 mm
    r=np.hypot(x+bx,z+bz); T=np.ones((len(x),len(Em))); out=dict(He=0.,Al=0.,H=0.)
    nHe=62.7e-3/3.016*.6022*5333; nAl=2.70/26.98*.6022*.231; nH=1.55*.0207/1.008*.6022*.3326; dz=.5
    for y in np.arange(-35,51,dz)+dz/2:
        g=r<np.interp(y,zg,rg,left=0,right=0); a=(r<np.interp(y,zv,ra))&~g; c=(r<np.interp(y,zv,rw))&~a&~g
        for k,m,n in(('He',g,nHe),('Al',a,nAl),('H',c,nH)): q=m[:,None]*n*sv*dz/10; ab=T*(1-np.exp(-q)); out[k]+=(ab*wE).sum()/len(x); T=T*np.exp(-q)
        T=T*np.exp(-1.*c[:,None]*1.55*.0207/1.008*.6022*20.5*dz/10*(ex))*np.exp(-ex*dz/10*(1.*c[:,None]*.36+a[:,None]*.0603*1.5))   # C, O, H, Al scattering out
    return {k:round(v) for k,v in out.items()}
print('3He capsule, no scattering',run(-2.2+12.2,-1.2+5.7,0),' with H scattering out',run(10,4.5,1))
r=np.hypot(x-2.2+22,z-1.2-1.3); print('B4C disc r 30.25: beam fraction',(r<30.25).mean(),'absorbed',round(wE.sum()*(r<30.25).mean()))
