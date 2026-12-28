"""alcol.py -- beam-weighted aluminium and carbon column of the drawn capsule (vertical axis, no lean): Al volume column from the Geant4 polycones -> printed"""
import io,contextlib,re,numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import beamden as B
s=open('/home/dylan/CLionProjects/MX17_Full_Geant/src/DetectorConstruction.cc').read()
def arr(n): return np.array([float(x) for x in re.findall(r'(-?[\d.]+)\*mm',re.search(n+r'\[n\w+\] = \{(.*?)\};',s,re.S)[1])])
z=np.arange(-35,51,.05); ro=np.interp(z,arr('zVessel'),arr('roAl')); ri=np.interp(z,arr('zGas'),arr('roGas'),left=0,right=.75); r=np.hypot(B.GX,B.GZ); col=np.zeros_like(r)
for a,b in zip(ro,ri): col+=.05*((r<a)&(r>=b))
print('Al mass g',(col*.16).sum()*2.7e-3)
for o in((10,4.5),(10.9,7),(6,0),(0,0)):
    for w in(1,1.3): D=B.dens(19.55,o,w,0.); print('axis',o,'width x',w,'mean Al column over the whole beam %.2f mm'%((D*col).sum()*.16))
