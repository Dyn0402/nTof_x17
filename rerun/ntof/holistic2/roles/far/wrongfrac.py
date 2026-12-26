"""wrongfrac.py -- share of far single own-trigger tracks that are capsule electrons with a wrong angle, from the wall group (wallcheck2 baselines for real directions; near tracks give 0.96 for the right group). Share w solves cap = w*0.96 + (1-w)*b. -> wrongfrac.csv"""
import pandas as pd,numpy as np
t=pd.read_csv('wallcheck.csv'); b=pd.read_csv('wallcheck2.csv'); R=[]
for a in 'ACD':
    q=b[(b.cls!='single')&(b.arm==a)] if a!='D' else b[b.cls!='single']
    for l,rows in(('60-100',['60-100']),('100-400',['100-160','160-400'])):
        z=t[(t.arm==a)&t.s.isin(rows)]; n=z.n.sum(); c=(z.n*z.capsule).sum()/n; y=q[q.s==l]; B=(y.nD*y.capsule).sum()/y.nD.sum(); eB=np.hypot((B*(1-B)/y.nD.sum())**.5,.03); w=(c-B)/(.96-B); R.append(dict(arm=a,s=l,n=n,capsule_group=c,baseline=B,wrong=w,e=np.hypot((c*(1-c)/n)**.5/(.96-B),eB*(.96-c)/(.96-B)**2)))
R=pd.DataFrame(R); R.to_csv('wrongfrac.csv',index=False); print(R.round(3))
