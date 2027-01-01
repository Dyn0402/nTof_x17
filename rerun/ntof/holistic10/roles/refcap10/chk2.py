import pandas as pd,numpy as np
V='/media/ucla/work/ntof_pass2/holistic8/verify/w/'; r=pd.read_csv(V+'rates.csv').query("half=='all' and lo>=3 and hi<=16"); o=pd.read_csv('/media/ucla/work/ntof_pass2/holistic4/captrk/rates.csv').query("half=='all' and lo>=3 and hi<=16")
for nm,q in(('verify (tables of 30 Dec)',r),('old',o)):
    for s in('pt','off'):
        for a in 'AC':
            z=q[(q.arm==a)&(q.sel==s)&(((q.lo<8)&(q.cls=='par'))|(q.lo>=8))]; t=0
            for l,g in z.groupby('lo'): w=1/g.ecap**2; t+=(g.cap*w).sum()/w.sum()*(g.hi-g.lo).iloc[0]
            print(nm,s,a,round(t,3))
for t in('1.00','1.03'):
    p=pd.read_csv(V+f'peak_e{t}.csv'); p=p[(p.lo>=3)&(p.hi<=16)]; print(t,p.groupby(['arm','cls'])[['caps','pred']].sum().round(3).to_dict())
