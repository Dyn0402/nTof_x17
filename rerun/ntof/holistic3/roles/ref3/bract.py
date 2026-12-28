"""feasibility: 80Br / 80mBr / 82Br activity from 0.007 Br per Al atom in the beam (areal Al 2.7e-2 at/b = 4.5 mm, ASSUMED average over the beam)"""
import sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from br_en import rd; import numpy as np, inspect
from ear2_beam import flux
import uproot
h=uproot.open('/home/dylan/PycharmProjects/nTof_x17/ear2_beam/data/Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2']; v,e=h.to_numpy(); print(inspect.getsource(flux)[:900])
Ec=np.sqrt(e[1:]*np.maximum(e[:-1],1e-9)); N=v*np.log(e[1:]/np.maximum(e[:-1],1e-9)); print('n/pulse <0.5 eV',N[Ec<.5].sum(),' 0.5 eV-10 keV',N[(Ec>.5)&(Ec<1e4)].sum())
g=np.geomspace(1e-3,1e4,400000); dl=np.log(g[1]/g[0]); ph=np.interp(g,Ec,v); f=lambda n:(ph*np.interp(g,*rd(n))*dl)
al=f('13_27_Aluminum'); b79=f('35_79_Bromine')*.507; b81=f('35_81_Bromine')*.493; nA=2.7e-2; r=.007
print('Al captures/pulse',al.sum()*nA,' 79Br',b79.sum()*nA*r,'(thermal part',b79[g<.5].sum()*nA*r,') 81Br',b81.sum()*nA*r)
