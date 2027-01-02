"""signal_occ.py -- 3He(n,g) captures, internal pairs and X17 made in the campaign per neutron-energy bin. The 3He path is taken from Geant4 (3He(n,p) of ROOM1231 at the
time of flight of the beam neutrons), not from the ray trace of round 8. Cross sections: sens_lib of round 8 (e1, m1, hypotheses). -> signal.csv"""
import sys,os,numpy as np,pandas as pd
sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17','/media/ucla/work/ntof_pass2/holistic8/early']; cwd=os.getcwd(); os.chdir('/media/ucla/work/ntof_pass2/holistic8/early')
from ear2_beam import flux; from sept26_prelim_analysis import endf as EN; import sens_lib as S
os.chdir(cwd); OUT='/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/holistic11/roles/occ11/'; NP=1.68e18/7e12
N,ed=flux.per_pulse(); C=np.r_[0,np.cumsum(N)]; cum=lambda E:np.interp(np.log(E),np.log(ed),C)
T=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic10/room10/cache/new_3He_141_tal.parquet'); h=T[(T.kind==2)&(T.name=='He3Gas')&(T.Z==2)]
tb=lambda b:1e-3*10**((b-1)/8.)*1e3     # us
E_of=lambda t:939.565e6*(1/np.sqrt(1-(19.57/299.792458/t)**2)-1)      # eV at the capsule (y = +7 cm is the middle)
snp=lambda E:EN.sigma_at('He3','np',np.minimum(E,1.99e7)); nd=.0627*.6022/3.016
B=[(1e3,1e4),(1e4,1e5),(1e5,3e5),(3e5,1e6),(1e6,2e6),(2e6,5e6),(5e6,2e7)]
g=h.groupby('tb').nw.sum(); gv=h.groupby('tb').v.sum(); R=[]
for b in range(1,30):       # effective thickness per time bin: reactions / neutrons / sigma
    t1,t2=tb(b),tb(b+1); E1,E2=E_of(t2),E_of(t1); n=cum(E2)-cum(E1); Em=np.sqrt(E1*E2); s=snp(Em); x=-np.log(1-min(g.get(b,0)/n,.95))/s; R.append((t1,t2,E1,E2,n,g.get(b,0),x/nd,x/nd*gv.get(b,0)**.5/max(g.get(b,1),1)))
R=pd.DataFrame(R,columns='t1 t2 E1 E2 n np path_cm err'.split())
q=R[(R.E1>1e5)&(R.E2<2e6)]; L=float((q.path_cm/q.err**2).sum()/(1/q.err**2).sum()); print('mean gas path of a beam neutron %.3f cm (round 8 ray trace: hit .41-.48 x 1.8-2.05 cm = .74-.98)'%L)
c=np.sqrt(ed[1:]*ed[:-1]); O=[]
for a,b in B:
    m=(c>=a)&(c<b); E=c[m]; n=N[m]*NP; ab=1-np.exp(-snp(E)*nd*L); fac=n*ab/snp(E); sg=S.e1(E)+S.m1(E); cap=(fac*sg*1e-6); ce=(fac*EN.sigma_at('He3','capture',np.minimum(E,1.99e7))).sum(); H,_,_=S.hyp(E)
    O.append(dict(E0=a,E1=b,t0=S.tof(b),t1=S.tof(a),neutrons=N[m].sum(),captures=cap.sum(),captures_ENDF=ce,Em=np.exp((cap*np.log(E)).sum()/cap.sum()),pairs_low=cap.sum()*2.13e-3,pairs_high=cap.sum()*4.6e-3,**{'X_'+k:(fac*v*1e-6).sum() for k,v in H.items()}))
O=pd.DataFrame(O); __name__=="__main__" and O.to_csv(OUT+'signal.csv',index=False); print(O.to_string(float_format=lambda v:'%.3g'%v)); print('captures .1-2 MeV %.3g'%O[(O.E0>=1e5)&(O.E1<=2e6)].captures.sum(),' all %.3g'%O.captures.sum(),' X17 ATOMKI %.3g table %.3g'%(O.X_ATOMKI.sum(),O.X_table.sum()))
