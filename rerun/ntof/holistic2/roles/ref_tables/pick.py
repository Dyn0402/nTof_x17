"""pick.py -- the sub-runs of test (1): fixed ones + random (seed 20261226); with the PSA partial file that covers the middle bunch"""
from cm import *; import pandas as pd,numpy as np
S=sorted(os.path.basename(f)[9:-8] for f in glob.glob(TR+'*.parquet')); rng=np.random.default_rng(20261226)
fix=['run_139_stat090_0002','run_158_stat090_0001','run_162_stat090_0009','run_79_stat090_0000','run_104_stat090_0016','run_147_stat090_0003']
L=[x for x in fix if x in S]+list(rng.choice([s for s in S if s not in fix],7,replace=False)); R=[]
for s in L:
    t=pd.read_parquet(TR+f'triggers_{s}.parquet',columns=['ntof_run','bunch','in_bunch','burst']); t=t[t.in_bunch]; n=int(t.ntof_run.value_counts().index[0]); b=t[t.ntof_run==n].bunch.astype(int); q=(b.min()+b.max())//2 if rng.random()<.5 else int(rng.integers(b.min(),b.max()))
    d=f'/eos/experiment/ntof/processing/official/completed/{n}'; l=ls(d)
    f=sorted(a for a,z in (l or []) if a.startswith('run') and a.endswith('.root')); k=min(max(int(q-1)//80,0),len(f)-1) if f else -1
    R.append(dict(key=s,ntof_run=n,bmin=b.min(),bmax=b.max(),q=q,file=d+'/'+f[k] if f else '',nfiles=len(f))); print(R[-1],flush=True)
pd.DataFrame(R).to_csv('pick.csv',index=False)
