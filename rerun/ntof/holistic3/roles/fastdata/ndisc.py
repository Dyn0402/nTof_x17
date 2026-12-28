"""ndisc.py -- 12B decays per pulse in disc+frame from split.csv, none.csv, accept.csv; prediction against the distance d of disc and beam; -> ndisc.csv, pred_overlap.csv
Two normalisations: absolute (A12/acceptance) and relative to the capsule's 970. Three no-target choices."""
import pandas as pd,numpy as np
S=pd.read_csv('split.csv'); A=pd.read_csv('accept.csv').groupby(['sample','cut']).p1000.sum().unstack(0)
s=S[(S.cfg=='B4C')&(S.ref=='3Hew')&(S.sel=='all')&(S.t0==6)].set_index(S[(S.cfg=='B4C')&(S.ref=='3Hew')&(S.sel=='all')&(S.t0==6)].cut.astype(str).str.replace('.0','',regex=False))
A.index=A.index.astype(str).str.replace('.0','',regex=False)
none,en=.160,.015; rows=[]
for c in ('3.3','4','5','6','7'):
    cap=A.loc[c,['capsule (10,4.5)','capsule (6,0)']].mean()/1e3; dv=A.loc[c,[k for k in A if k.startswith('disc')]]/1e3; disc=dv['disc centre fast']; x=s.loc[c,'x']; ex=s.loc[c,'ex']; A12=s.loc[c,'A12']
    for lab,b8 in(('8Li 0',0.),('8Li 0.012',.012)):
        xd=x-none-b8; e=np.hypot(ex,en)/xd; rows.append(dict(cut=c,li8=lab,x=x,xdisc=xd,rel_stat_none=e,capsule_abs=A12/cap,N_abs=xd*A12/disc,N_rel=xd*970*cap/disc,acc_spread=dv.std()/dv.mean()))
R=pd.DataFrame(rows); R.to_csv('ndisc.csv',index=False); print(R.round(3).to_string())
O=pd.read_csv('overlap.csv'); P=[]
for _,o in O[O.ang==158].iterrows():
    # 155 atoms = whole fast beam through 2.5 mm B4C; ring: 1.5 mm CFRP, scaled from 9 atoms at the photo offset
    B=155.; ring=9*o.fast_ring/np.interp(26.,O[O.ang==158].d,O[O.ang==158].fast_ring); slow=80*o.slow
    P.append(dict(d=o.d,slow_overlap=o.slow,fast=B*o.fast,ring=ring,slow11B=slow,sum1=B*o.fast+ring+slow,sum19=1.97*(B*o.fast+ring)+slow))
P=pd.DataFrame(P); P.to_csv('pred_overlap.csv',index=False); print(P.round(2).to_string())
