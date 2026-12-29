"""mkpts.py in.parquet... out.csv n -- unweighted capture points (volume,x,y,z) drawn with the weights"""
import sys,numpy as np,pandas as pd
d=pd.concat([pd.read_parquet(f) for f in sys.argv[1:-2]]); r=np.random.default_rng(3); n=int(sys.argv[-1]); i=r.choice(len(d),n,p=(d.weight/d.weight.sum()).to_numpy()); q=d.iloc[i]
pd.DataFrame(dict(volume='He3Cap_Al',x=q.cap_x.round(3),y=q.cap_y.round(3),z=q.cap_z.round(3))).to_csv(sys.argv[-2],index=False); print(len(d),'points ->',n)
