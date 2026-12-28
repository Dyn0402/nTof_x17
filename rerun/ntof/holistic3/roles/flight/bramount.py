"""bramount.py -- bromine atoms relative to aluminium atoms in the beam, from resonance counts of the same run (PSS): N = phi(E) x I_res x atoms x efficiency(assumed equal per capture)"""
import numpy as np,uproot,rf
from brfit import W,one,load,br
from peakfit import P,fit,load as l2
F=uproot.open('/home/dylan/PycharmProjects/nTof_x17/ear2_beam/data/Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2'];v,e=F.to_numpy();phi=lambda E:np.interp(E,np.sqrt(e[1:]*np.maximum(e[:-1],1e-9)),v)
S3=lambda E:5333*np.sqrt(.0253/E)
def integ(f,a,b): E=np.geomspace(a,b,40001);return np.trapezoid(f(E),np.log(E))
z=np.load('d/f_224570.npz');pulses=z['prot'].sum()/7e12;R=[]
from peakfit import cap
for a0 in(6,9,11):
    Y,TE=load(['224570'],'PSS',a0,16);out=[]
    for w in W[:4]:
        q,er,c2,nd,T,vv,m,b=one(Y,TE,w);x=(m-b).sum()/pulses;I=integ(br,w[1]*.93,w[1]*1.07);out.append(x/phi(w[1])/I);print(a0,w[0],f'excess {x:.2f} per pulse, I {I:.1f} b, counts/(flux b) {out[-1]:.3g}')
    Y2,TE=l2(['224570'],a0,16,('PSS',));q,er,c2,nd,T,vv,m,b=fit(Y2,TE,P[0],starts=(19.6,19.7));x=(m-b).sum()/pulses;I=integ(cap('13_27_Aluminum'),5700,6100);al=x/phi(5900)/I
    print(f'amp>{z["AE"][a0]:.0f} mV: Al excess {x:.3f}+-{x*er[1]/q[1]:.3f} I {I:.4f}  -> atoms Br/Al = {np.median(out)/al:.4f}')
