from lib import *
import os
fs=[f for f in sorted(glob.glob('trg2/22????.parquet'))]; H={}
nb=0
for f in fs:
    b=pd.read_parquet(f.replace('.parquet','_b.parquet')) if os.path.exists(f.replace('.parquet','_b.parquet')) else None
    if b is None or not len(b) or b.q.mean()<1e12 or int(b.run.iloc[0])<224560: continue
    d=pd.read_parquet(f); d=d[d.ctl==0]; a=d.arm.to_numpy(); d=d[(d[[f'g{i}' for i in range(4)]].max(axis=1)>=WT[a])&(d[['p1','p2']].max(axis=1)>=PT[a])].sort_values(['bunch','t']); nb+=len(b)
    t=(d.bunch.to_numpy('f8')*1e6+d.t.to_numpy('f8')*1e3); arm=d.arm.to_numpy(); tt=d.t.to_numpy()
    for lag in range(1,8):
        dt=t[lag:]-t[:-lag]; m=(dt<3)&(arm[lag:]!=arm[:-lag]); 
        for lo,hi in((3,8),(8,12),(12,20),(25,80)):
            q=m&(tt[:-lag]>=lo)&(tt[:-lag]<hi); H[lo]=H.get(lo,0)+np.histogram(dt[q]*1e3,np.r_[0,50,100,200,300,500,1000,2000,3000])[0]
print('bunches',nb); [print(k,'pairs per 100 ns bin width',(v/np.diff([0,50,100,200,300,500,1000,2000,3000])*100).round(1)) for k,v in H.items()]
