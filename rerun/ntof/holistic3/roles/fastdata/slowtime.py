"""slowtime.py -- 11B(n,g)12B in the disc with the measured thermal cross section (9.09 +- 0.10 mb, EXFOR 31768017; ENDF 5.5 mb below 1 keV) and its arrival time: atoms per pulse, and the amplitude A_eff (as exp(-t/29.14) seen in 6-20 ms, and from 40 ms). -> prints"""
import sys,numpy as np; Y='/media/ucla/work/ntof_pass2/holistic2/yield/'; sys.path.insert(0,Y)
from endf6 import T; from ear2_beam import flux
E,s=T(Y+'xs/005_B_011.endf').xs(102); n,e=flux.per_pulse(); N10,N11=.0055,.0220; tau=29.14; tot={k:0. for k in('1/v','res')}; win=0; late=0
for i in range(len(n)):
    lo,hi=max(e[i],5e-4),e[i+1]
    if hi<=lo or n[i]==0 or hi>1e8: continue
    g=np.geomspace(lo,hi,401); c=np.sqrt(g[1:]*g[:-1]); w=np.diff(np.log(g)); w=w/w.sum()*n[i]; x=N10*3840*np.sqrt(.0253/c); ab=(1-np.exp(-x))/x; v=9.09e-3*np.sqrt(.0253/c); en=np.interp(c*1e-6,E,s)*1e-3; r=np.maximum(en-5.5e-3*np.sqrt(.0253/c),0)*(c>1e3)
    a=w*N11*ab; tot['1/v']+=(a*v).sum(); tot['res']+=(a*r).sum(); t0=19.5/13831.6/np.sqrt(c)*1e3; q=a*(v+r); F=lambda t:np.where(t>t0,1-np.exp(-np.maximum(t-t0,0)/tau),0); win+=(q*(F(20.)-F(6.))).sum(); late+=(q*np.exp(t0/tau)*(t0<40)).sum()
print(tot,'sum',sum(tot.values())); ref=np.exp(-6/tau)-np.exp(-20/tau); print('equivalent amplitude at t=0: 6-20 ms %.1f, after 40 ms %.1f'%(win/ref,late))
