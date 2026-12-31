"""norm.py -- (c) beam neutrons of the phase space (x .5 old weights x .86) against the measured flux file, per 8.5e12 p; parts partition check"""
import numpy as np,pandas as pd
from ear2_beam import flux
J='/home/dylan/.claude/jobs/22d6414e/tmp/flashbeam/'
c='pdg T x y h ux uy uz t w cc fc cproc src ib'.split()
rd=lambda f:pd.read_csv(f,sep=r'\s+',comment='#',names=c)
P=rd('/media/ucla/work/nTof_x17/gamma_flash/g4/hall_ps/station_ps.txt'); print(len(P),'sum w*.5',P.w.sum()/2)
tot=0
for k in('N','G','F'):
    d=rd(J+k+'.txt'); tot+=len(d); print(k,len(d),'w/2 %.3g'%(d.w.sum()/2),d.pdg.value_counts().head(3).to_dict(),'ib',d.ib.mean().round(2),'T',d['T'].min(),d['T'].max())
print('N+G+F',tot)
m=(P.ib==1)&(P.pdg==2112); print('B1 = beam n > 5 MeV:',(m&(P['T']>5)).sum(),'(131994/131995 lines used)  beam n < 5:',(m&(P['T']<=5)).sum(),'beam not n:',((P.ib==1)&(P.pdg!=2112)).sum(),'field',(P.ib==0).sum())
b=P[(P.pdg==2112)&(P.ib==1)]; r=np.hypot(b.x,b.y); print('r50,r90,r99 cm',np.quantile(r,[.5,.9,.99]))
n,e=flux.per_pulse(); C=np.r_[0,np.cumsum(n)]*8.5/7; print('flux file up to %.3g eV'%e[-1])
for lo,hi in((1e3,1e5),(1e5,1e6),(1e6,5e6),(5e6,2e7),(2e7,1e8),(1e8,2e8),(2e8,1e9),(5e6,1e9)):
    m=(b['T']*1e6>=lo)&(b['T']*1e6<hi); s=b.w[m].sum()/2; es=np.sqrt((b.w[m]**2).sum())/2; f=np.interp(np.log(hi),np.log(e),C)-np.interp(np.log(lo),np.log(e),C)
    print(f'{lo:.0e}-{hi:.0e} eV sim {s:.3g}+-{es:.2g} x.86 {s*.86:.3g} flux {f:.3g} ratio x.86/flux {s*.86/f if f else np.nan:.2f}')
