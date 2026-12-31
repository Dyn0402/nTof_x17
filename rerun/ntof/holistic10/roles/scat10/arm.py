"""per second arm: data, Geant4 with efficiencies, births turned at random (r2) or not (u2), narrow sample of slope10 (trigger line < 20 mm from the axis, |h1|<60, chord slope < .45)"""
import sys,os; H=os.getcwd(); R='/media/ucla/work/ntof_pass2/holistic9/ring'; sys.path.insert(0,R); os.chdir(R); from t1 import *; import pandas as pd,numpy as np
w=data(); w=w[~w.gr].copy(); w['a2l']=w.arm2; L=lambda f:pd.read_parquet(f).assign(a2l=lambda m:np.where(m.t==m.pair.str[0],m.pair.str[1],m.pair.str[0])); r,u=L('mod_r2.parquet'),L('mod_u2.parquet'); print(r.columns.tolist())
os.chdir('/media/ucla/work/ntof_pass2/holistic10/slope10'); s=pd.read_parquet('sec.parquet'); s=s[~s.graz&(s.c1.abs()<20)&(s.h1.abs()<60)&s.cl2.abs().lt(.45)&s.ch2.abs().lt(.45)]; s['R']=np.maximum((s.tl2-s.cl2).abs(),(s.th2-s.ch2).abs()); os.chdir(H)
B=[0,.1,.2,.3,.5,2]; er=lambda q:(q.groupby('id').w.sum()**2).sum()**.5
for m in (r,u): m['R']=np.maximum((m.tmu-m.su).abs(),(m.tmv-m.sv).abs()); 
k=lambda m:(m.c1.abs()<20)&(m.h1.abs()<60)&(m.su.abs()<.45)&(m.sv.abs()<.45)
O=[]
for a in ('A','B','C','D','ACD'):
    d=s[s.arm2.isin(list(a))]; 
    for nm,m in (('turned',r),('as born',u)):
        q=m[k(m)&m.a2l.isin(list(a))]
        for lab,lo,hi in (('all',0,9),('<.2',0,.2),('>.2',.2,9),('>.3',.3,9)):
            n=((d.R>=lo)&(d.R<hi)).sum(); z=q[(q.R>=lo)&(q.R<hi)]; O.append(dict(arm=a,births=nm,R=lab,data=n,g4=z.w.sum(),e=er(z),ratio=n/z.w.sum(),er=n/z.w.sum()*np.hypot(n**-.5,er(z)/z.w.sum())))
O=pd.DataFrame(O); O.to_csv('arm.csv',index=False); print(O.round(2).to_string())
s.to_parquet('narrow.parquet')
