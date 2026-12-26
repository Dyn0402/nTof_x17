"""acc_keys.py -- puts run, sub-run and event number to the rows of b1*.parquet (same loop order; checked on the time) -> acc_b1*.parquet"""
import numpy as np,pandas as pd,glob
S1='/media/dylan/data/x17/sept26_prelim/stage1/candidates_{}_{}.parquet'
for arm,run,name in (('D','run_145','b1_run_145'),('D','run_104','b1_run_104'),('A','run_145','b1A_run_145'),('C','run_145','b1C_run_145')):
    R=[]
    for f in sorted(glob.glob(f"scan{'' if arm=='D' else arm}_{run}_*_x.npz")):
        sub='_'.join(f.split('_')[3:5]) ; X=np.load(f); Y=np.load(f.replace('_x.npz','_y.npz')); c=pd.read_parquet(S1.format(run,sub),columns=['eventId','coinc_'+arm,'is_flash']); c=c[c['coinc_'+arm]&(c.is_flash==0)]
        ix=dict(zip(X['ev'],X['ms'])); iy=set(Y['ev']); R+=[(run,sub,int(e),ix[e]) for e in c.eventId if e in ix and e in iy]
    K=pd.DataFrame(R,columns=['run','sub','e','ms2']); T=pd.read_parquet(name+'.parquet').reset_index(drop=True); assert len(K)==len(T),(name,len(K),len(T)); assert np.allclose(K.ms2,T.ms,equal_nan=True); pd.concat([T,K[['run','sub','e']]],axis=1).to_parquet('acc_'+name+'.parquet'); print(name,len(T))
