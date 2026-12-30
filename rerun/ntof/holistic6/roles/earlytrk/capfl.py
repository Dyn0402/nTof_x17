"""capfl.py -- captures in the capsule's aluminium per nominal pulse from beam-only runs at .0236-.6 eV (cph*) and 1-50 meV (cappts), against captrk's capsflux (flat 1/v scaling below 8 ms); room runs in the same bins -> capfl.csv, cph.parquet"""
import glob,os,sys,uproot,numpy as np,pandas as pd; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ear2_beam import flux
n,e=flux.per_pulse(); c=np.sqrt(e[1:]*e[:-1]); tt=19.65/np.sqrt(2*c*1.602177e-19/1.674927e-27)*1e3; tof=lambda E:19.65/np.sqrt(2*E*1.602177e-19/1.674927e-27)*1e3; cum=np.r_[0,n.cumsum()]
def NP(a,b): return np.interp(np.log(b),np.log(e),cum)-np.interp(np.log(a),np.log(e),cum)
R=os.path.expanduser('~/.claude/jobs/22d6414e/tmp/earlytrk/run/'); L=[]; N=0
for f in sorted(glob.glob(R+'cph*_t0.root')): a=uproot.open(f)['EventTree'].arrays(['cap_x','cap_y','cap_z','weight','neutron_E_eV','al_primary_MeV'],library='pd'); N+=len(a); a=a[a.al_primary_MeV>0]; L.append(a[a.cap_y.between(-75,25)&(np.hypot(a.cap_x+15.2,a.cap_z+8.1)<22)])
h=pd.concat(L); h.to_parquet('cph.parquet'); q=pd.read_parquet('../../holistic4/captrk/cappts.parquet'); T=[3,5,8,10,12,14,16,20,25.]; O=[]; old=pd.read_csv('../../holistic4/captrk/capsflux.csv'); k0=(old.cap_per_ms*(old.hi-old.lo))[(old.lo>=8)&(old.hi<=12)].sum()/(n*tt)[(tt>8)&(tt<12)].sum()
for lo,hi in zip(T[:-1],T[1:]):
    r=dict(lo=lo,hi=hi,flux1v=k0*(np.interp(np.log(tof(lo)**-2),np.log(tt[::1]**-2),np.cumsum(n*tt))-np.interp(np.log(tof(hi)**-2),np.log(tt**-2),np.cumsum(n*tt))))
    for nm,d,M,a,b in (('high',h,N,.0236,.6),('low',q,3.2e6,.001,.05)): t=tof(d.neutron_E_eV); w=d.weight[(t>lo)&(t<hi)]*NP(a,b)/M; r[nm]=w.sum(); r['e_'+nm]=(w**2).sum()**.5
    s=old[(old.lo>=lo)&(old.hi<=hi)]; r['captrk']=(s.cap_per_ms*(s.hi-s.lo)).sum() if lo>=8 else k0*(n*tt)[(tt>lo)&(tt<hi)].sum(); r['y_high']=np.average(h.cap_y[(tof(h.neutron_E_eV)>lo)&(tof(h.neutron_E_eV)<hi)],weights=h.weight[(tof(h.neutron_E_eV)>lo)&(tof(h.neutron_E_eV)<hi)]) if hi<=8 else np.nan; O.append(r)
O=pd.DataFrame(O); O['new_over_old']=np.where(O.hi<=8,O.high,O.low)/O.captrk; O.to_csv('capfl.csv',index=False); print(N,NP(.0236,.6),NP(.001,.05)); print(O.round(3).to_string())
