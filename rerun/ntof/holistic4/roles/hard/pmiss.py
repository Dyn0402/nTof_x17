"""pmiss.py -- P(wall | plastic > 3) of the MISSING pulses = (data p3 - G4 p3)/(data s3 - G4 s3), six bars, per time slice; and same-arm bar-bar share of the missing part from coint -> pmiss.csv"""
import pandas as pd,numpy as np; D='../../holistic3/room/'; six=['A1','A2','B2','C1','C2','D1']; R=[]
for tg in('_t1.0079-4','_t4-7','_t7-19.95',''):
    d=pd.read_csv(D+f'base_data{tg}.csv'); m=pd.read_csv(D+f'base_mc{tg}.csv')
    for per,edge in(('none','edge none lead'),('B4C','edge none lead'),('3He','edge 3He lead')):
        a=d[(d.per==per)&d.bar.isin(six)].sum(numeric_only=True)
        for e in(0,1):
            b=m[(m.set==per)&m.bar.isin(six)].sum(numeric_only=True); 
            if e: b=b+m[(m.set==edge)&m.bar.isin(six)].sum(numeric_only=True)
            ds,dp=a.s3-b.s3,a.p3-b.p3; es=(a.v_s3+b.v_s3)**.5; ep=(a.v_p3+b.v_p3)**.5; R.append(dict(t=tg or 'all',per=per,edge=e,data_s=a.s3,mc_s=b.s3,P_data=a.p3/a.s3,P_G4=b.p3/b.s3,eP_G4=(b.v_p3**.5)/b.s3,miss_s=ds,P_miss=dp/ds,e=np.hypot(ep,dp/ds*es)/ds))
R=pd.DataFrame(R); R.to_csv('pmiss.csv',index=False); print(R.round(3).to_string())
