"""obs.py -- the data side: neighbour pairs, in time and displaced, with doca < 20 mm, |height| < 45 mm, vertex < 150 mm -> obs.parquet (weight 1 in time, -16/450 displaced). Prints counts only with `show`."""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; os.chdir(P2); sys.path.insert(0,P2)
import pandas as pd,numpy as np,lib; d=lib.load(); d=d[(d.w>=0)&~d.pair.isin(lib.OPP)&d.base&(d.vax<150)&~(d.pair.str.contains('D')&(d.w<2))].drop_duplicates(['run','sub','pid','inn','off'])
d=d[d.inn|d.off]; os.chdir(HERE); d.assign(s=d.w,wt=np.where(d.inn,1.,-16/450))[['run','sub','event_id','pid','pair','s','ms','inn','off','open','vax','vy','doca','wt','arm1','mv2','late']].to_parquet('obs.parquet')
if 'show' in sys.argv: print(d.groupby([pd.cut(d.vax,[0,20,60,100,150]),'inn'],observed=True).size())
