"""xsfold.py -- atoms per nominal pulse in the B4C disc (whole beam on it) from ENDF/B-VIII.0: 8Li, 11Be; mean neutron energy of each reaction"""
import sys,numpy as np; Y='/media/ucla/work/ntof_pass2/holistic2/yield/'; sys.path.insert(0,Y)
from endf6 import T; from ear2_beam import flux
n,e=flux.per_pulse(); c=np.sqrt(np.maximum(e[1:]*e[:-1],1e-30))/1e6; t=T(Y+'xs/005_B_011.endf'); N11=.0220e-3
print('sections',sorted(k for k in t.S if k[0]==3)); 
for mt,nm in((107,'8Li 11B(n,a)'),(103,'11Be 11B(n,p)')):
    if (3,mt) in t.S:
        E,s=t.xs(mt); y=np.interp(c,E,s,left=0,right=s[-1]); print(nm,'thr',E[0],'max E',E[-1],'peak',s.max(),'mb at',E[s.argmax()],'atoms/pulse',(y*n).sum()*N11, 'below 20 MeV',(y*n)[c<20].sum()*N11,'median E',np.interp(.5,np.cumsum(y*n)/(y*n).sum(),c))
for lo,hi in((1,5),(5,10),(10,20),(13.6,20),(20,100)): k=(c>lo)&(c<hi); print('beam neutrons',lo,hi,'MeV: %.3g'%n[k].sum())
