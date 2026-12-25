"""ghost.py -- are the late emulated-but-not-recorded triggers duplicated pulses?  Exact amplitude (float32) matches of wall hits > 10 mV at two times / bunches."""
import glob,sys,numpy as np,pandas as pd
for f in sys.argv[1:]:
    d=pd.read_parquet(f); d=d[(d.det<4)&(d.mV>10)&(d.t_ns>1e6)]; d['k']=d.det.astype(int)*10+d.detn; q=d.merge(d,on=['k','mV'],suffixes=('','2')); q=q[(q.bunch!=q.bunch2)|(q.t_ns!=q.t_ns2)]; print(f,len(d),'pairs with identical amplitude',len(q)); q['db']=q.bunch2-q.bunch; q['dt']=(q.t_ns2-q.t_ns)/1e6
    print(q.db.value_counts().head(5).to_dict()); s=q[(q.db==0)&(q.dt>0)]; print('same bunch',len(s),'dt ms',np.percentile(s.dt,[1,25,50,75,99]).round(4) if len(s) else '', np.unique(s.dt.round(3),return_counts=True) if len(s)<60 else np.histogram(s.dt,20))
    if len(s): print(s[['bunch','det','detn','mV','t_ns','t_ns2']].head(6))
