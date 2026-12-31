"""ac2.py -- A-C counts inside 20 mm when the capsule axis is moved (colbias: 4.8 mm nearer to A), and with the slopes check."""
import pandas as pd,numpy as np
d=pd.read_parquet('in.parquet'); d=d[(d.pair=='AC')&d.good&d.tok&(d.doca<20)].sort_values('mv2',ascending=False).drop_duplicates(['f','pid']); AX=np.array([-.082,1.,.097]);AX/=np.linalg.norm(AX); V=d[['Vx','Vy','Vz']].to_numpy()
n=pd.read_parquet('in.parquet'); n=n[~n.pair.isin(['AC','BD'])&n.good&n.tok&(n.doca<20)].sort_values('mv2',ascending=False).drop_duplicates(['f','pid']); Vn=n[['Vx','Vy','Vz']].to_numpy()
for dz in (-10,-5,0,5,10):
    f=lambda V:(lambda v:np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1))(V-np.array([-12.2,-35.,-5.7+dz])); a=f(V); h=np.abs(V[:,1]+35)<45; k=h&(a<20); r=d.open.between(129.1,164.5).to_numpy(); u=(d.open>164.5).to_numpy(); q=f(Vn)[np.abs(Vn[:,1]+35)<45]; print('dz',dz,'A-C region',(k&r).sum(),'above',(k&u).sum(),'side band',(h&(a>30)&(a<60)&(d.open>150)).sum(),'neighbours',np.histogram(q,[0,20,60,100,150])[0])
