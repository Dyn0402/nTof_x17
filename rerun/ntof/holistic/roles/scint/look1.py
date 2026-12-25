import pandas as pd,numpy as np,glob
C=pd.concat([pd.read_parquet(f) for f in glob.glob('cand/*.parquet')]); C['w']=C[[f's{i}' for i in range(4)]].max(axis=1); C['p']=C[['p1','p2']].max(axis=1)
WT=np.array([26,35,38,37.]);PT=np.array([112,136,151,130.])
C['x']=C.w/WT[C.arm]; C['y']=C.p/PT[C.arm]; big=C[(C.x>1.6)&(C.y>1.6)]
print('dt of nearest DREAM for big cand',np.histogram(big.dt,[-1e9,-1000,-200,-100,-50,-20,0,20,50,100,200,1000,1e9])[0]); print(big[big.dt.abs()<100].groupby('arm').dt.describe().round(1))
big=big.assign(f=big.dt.abs()<100); print('eff vs since [us]'); print(big.groupby(pd.cut(big.since,[0,5,50,150,200,210,220,250,300,400,600,1000,3000,1e5])).f.agg(['mean','size']))
print('eff vs t, since>400us'); l=big[(big.since>400)]; print(l.groupby(pd.cut(l.t,[.9,1.,1.1,1.5,2,3,5,8,12,20,40,60,74,76,79])).f.agg(['mean','size']))
C['f']=C.dt.abs()<100; L=C[(C.since>400)&(C.t<74)&(C.t>1.2)]
for a in range(4):
    c=L[(L.arm==a)&(L.x>1.5)]; print('ABCD'[a],'plastic turn-on'); print(c.groupby(pd.cut(c.y,[.5,.7,.8,.85,.9,.94,.97,1,1.03,1.06,1.1,1.15,1.2,1.3,1.5,2,4])).f.agg(['mean','size']).T.round(3).to_string())
    c=L[(L.arm==a)&(L.y>1.5)]; print('ABCD'[a],'wall turn-on'); print(c.groupby(pd.cut(c.x,[.5,.7,.8,.85,.9,.94,.97,1,1.03,1.06,1.1,1.15,1.2,1.3,1.5,2,4])).f.agg(['mean','size']).T.round(3).to_string())
