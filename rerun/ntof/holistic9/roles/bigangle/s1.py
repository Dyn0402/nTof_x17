"""s1.py -- pairs by trigger arm > second arm and ring: seen (ref6a's cached selection), 12B+Al (cls_mod), crossing (bd). Only cached tables."""
import pandas as pd,numpy as np
D='/media/ucla/work/ntof_pass2/holistic6/ref6a/'; d=pd.read_parquet(D+'dcls.parquet');R=pd.read_parquet(D+'cls_mod.parquet');C=pd.read_parquet(D+'bd.parquet')
print(R.columns.tolist(),C.columns.tolist()); print(d.columns.tolist())
B=[0,20,60,100,150,200,250,350]
f=lambda z:z.groupby([z.t+'>'+np.where(z.t==z.pair.str[0],z.pair.str[1],z.pair.str[0]),pd.cut(z.vax,B,right=False)],observed=False).w.sum().unstack()
o=pd.concat({'seen':f(d),'b12al':f(R).round(1),'cross':f(C).round(1)}).swaplevel().sort_index(); o.columns=['-'.join(map(str,(int(c.left),int(c.right)))) for c in o.columns]; print(o.to_string())
