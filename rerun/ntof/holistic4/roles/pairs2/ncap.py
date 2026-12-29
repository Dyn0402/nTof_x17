"""ncap.py -- 3He(n,g) captures in the live time of the used runs (>= 84), 1 ms bins (second version: live share of rerun/ntof/pass2/r4/cal/live_fraction.csv, runs 82-162, per pulse class weighted with protons). Yield per 7e12 p per slice: he3_rate.csv; time shape inside a slice: flux.py x black gas. Also live seconds for the cosmics -> ncap.csv, live2.csv"""
import pandas as pd,numpy as np; from ear2_beam import flux
d=pd.read_csv('../captrk/den.csv'); d=d[d.arm=='A'].drop_duplicates(['cls','odd']).groupby('cls')[['pulses','protons']].sum(); L=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/r4/cal/live_fraction.csv'); L=L[L.runs=='82-162']; r=pd.read_csv('he3_rate.csv').set_index('win')
N,e=flux.per_pulse(); tof=72.298*19.65/np.sqrt(e)/1e3; T=np.sort(tof); c=np.cumsum(N[::-1] if tof[0]>tof[-1] else N); c=np.r_[0,c]                         # neutrons with tof below T
# captures per neutron: gas black for (n,p); (n,g)/(n,p) constant
O=[]; LS=[]
for i,(lo,hi) in enumerate(((8,12),(12,26),(26,76))):
    ed=np.arange(lo,hi+.5,1.); w=np.diff(np.interp(ed,T,c)); w=w/w.sum(); lv={k:np.array([z.live_fraction.to_numpy()[min(np.searchsorted(z.lo_ms.to_numpy(),t,'right')-1,len(z)-1)] for t in ed[:-1]+.5]) for k,z in ((k,L[L.cls==k]) for k in ('ded','par'))}
    n=r.ngamma[f's{i}']*sum(d.protons[k]/7e12*(w*lv[k]).sum() for k in lv); tot=r.ngamma[f's{i}']*d.protons.sum()/7e12; ls=sum(d.pulses[k]*lv[k].sum()*1e-3 for k in lv); LS.append(ls); O.append(dict(win=f'{lo}-{hi}',captures=tot,captures_live=n,live_share_time=ls/(d.pulses.sum()*(hi-lo)*1e-3)))
O=pd.DataFrame(O); O.to_csv('ncap.csv',index=False); pd.DataFrame(dict(live_s=LS)).to_csv('live2.csv',index=False); print(O.round(3).to_string()); print('live captures',O.captures_live.sum().round(1),'live seconds',np.round(LS,1))
