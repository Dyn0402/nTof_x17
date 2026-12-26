"""dgain.py -- q_rel of D at x = 0-48 mm, runs 133-162 over 79-132 (late own-trigger singles, >= 26 ms)"""
import pandas as pd,numpy as np
D=pd.read_parquet('cache/own.parquet',columns=['arm','ms','run','nt','low_charge','point_like','x_local','q_rel']); D=D[(D.arm=='D')&(D.ms>=26)&(D.nt==1)&~D.low_charge&~D.point_like&D.x_local.between(0,48)]; D['l']=np.log(D.q_rel)
for l,h in ((0,48),(8,40),(16,32)):
    a,b=[D[D.x_local.between(l,h)&D.run.between(*r)].l for r in((79,132),(133,162))]; print(l,h,round(np.exp(b.median()-a.median()),3),'+-',round(1.25*np.hypot(a.std()/len(a)**.5,b.std()/len(b)**.5),3),len(a),len(b))
