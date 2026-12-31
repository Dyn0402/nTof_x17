"""slope.py -- (a) does the ratio flash charge / Garfield gain have a plateau at 460-510 V (the anchor of the factors 1.32, 1.34)? 90/10, 3He; also one-scan runs alone"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'../../holistic4/flashlink'); import os; os.chdir('/media/ucla/work/ntof_pass2/holistic4/flashlink')
from qv import d,lg
q=d[d.target.eq('3He')&(d.drift_v>=600)&(d.q_per_1e12p_nc>0)]; print('Garfield e-fold V at 460,500,540:',[round(1/np.polyval(np.polyder(lg),v),1) for v in(460,500,540)])
for c,vp in(('A',540),('C',525),('D',520)):
    x=q[q.det==c].copy(); x['n']=np.log(x.q_per_1e12p_nc)-np.polyval(lg,x.resist_v)
    for lo,hi in((400,470),(460,511),(500,541),(530,581)):
        s=x[(x.resist_v>=lo)&(x.resist_v<=hi)]
        if len(s)<5: continue
        k=np.polyfit(s.resist_v,s.n,1,cov=len(s)>6); k,e=(k[0][0],np.sqrt(k[1][0,0])) if len(s)>6 else (k[0],np.nan)
        print(c,lo,hi,'n',len(s),'d ln(Q/Garfield) per 10 V %.3f+-%.3f'%(10*k,10*e))
    x['v']=(x.resist_v/10).round()*10; r=x.groupby('v').n.median(); ref=np.interp(vp,r.index,r); print(c,'excess at work point relative to',{int(v):round(float(np.exp(ref-r[v])),2) for v in r.index if v<=510})
    rr=x.groupby('run').filter(lambda s:s.resist_v.max()-s.resist_v.min()>=35)
    for n,s in rr.groupby('run'):
        a=np.polyfit(s.resist_v,np.log(s.q_per_1e12p_nc),1)[0]; print('   ',c,n,len(s),'V %.0f-%.0f'%(s.resist_v.min(),s.resist_v.max()),'e-fold of the charge %.1f V'%(1/a),'Garfield there %.1f'%(1/np.polyval(np.polyder(lg),s.resist_v.mean())))
