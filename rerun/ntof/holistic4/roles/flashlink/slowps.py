"""slowps.py -- record file for --flash-ps: neutrons in the beam below 1 keV (absent from the hall phase space), flux from ear2_beam/flux.py, gaussian beam r50 10.9 mm, per 8.5e12 p. Weights x2 because red.py applies 0.5."""
import sys,numpy as np; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ear2_beam import flux
n,e=flux.per_pulse(); C=np.r_[0,np.cumsum(n)]; E=np.asarray(e); rng=np.random.default_rng(1); K=120000
u=np.exp(rng.uniform(np.log(2e-3),np.log(1e3),K)); d=np.exp(np.log(1e3/2e-3)/200); ed=np.geomspace(2e-3,1e3,201); f=np.diff(np.interp(np.log(ed),np.log(E),C))
b=np.clip(np.searchsorted(ed,u)-1,0,199); w=2*f[b]/np.bincount(b,minlength=200)[b]*8.5/7; print('sum',f.sum()*8.5/7)
s=10.9/1.1774/10; x,y=rng.normal(0,s,(2,K)); h=1890.; t=h/100/(np.sqrt(2*u/939.565e6)*0.299792458)
L=np.c_[np.full(K,2112),u*1e-6,x,y,np.full(K,h+.01),np.zeros(K),np.zeros(K),np.ones(K),t,w,np.zeros((K,4)),np.ones(K)]
np.savetxt('/home/dylan/.claude/jobs/22d6414e/tmp/flashlink/slow.txt',L,fmt=['%d']+['%.7g']*4+['%.8g']*3+['%.8g','%.8g']+['%d']*5,header='pdg T_MeV x_cm y_cm h_cm ux uy uz t_ns w cc fc cproc src ib')
