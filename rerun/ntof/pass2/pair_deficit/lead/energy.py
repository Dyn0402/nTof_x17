"""lead's check: fraction of full-trigger events with plastic energy above the capture limit, against time after the flash (own cut, trigger agent's calibrated table)"""
import pandas as pd,numpy as np
D=pd.read_parquet('/media/ucla/work/ntof_pass2/pair5/team/trigger/data_alltrig_t5.parquet'); print(list(D.columns),len(D))
K={(0,1):38.55,(0,2):42.87,(2,1):71.22,(2,2):68.25,(3,1):45.64,(3,2):58.01}
D=D[D.arm.isin([0,2,3])]; P=np.maximum(D.p1_on/D.arm.map({a:K[a,1] for a in (0,2,3)}),D.p2_on/D.arm.map({a:K[a,2] for a in (0,2,3)}))
b=pd.cut(D.t,[8,10,12,14,17,20,25,30,40,50,60,74]); s=P>3.2
for a,n in ((None,'all'),(0,'D'),(2,'A'),(3,'C')):
    m=s if a is None else s&(D.arm==a); g=pd.DataFrame(dict(b=b[m],a=P[m]>7.7,c=P[m]>9)).groupby('b',observed=True).agg(n=('a','size'),f77=('a','mean'),f9=('c','mean')); print(n); print((g.assign(f77=100*g.f77,f9=100*g.f9)).round(2).T.to_string())
