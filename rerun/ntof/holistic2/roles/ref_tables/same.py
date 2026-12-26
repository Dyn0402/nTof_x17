"""same.py -- test (6): r4 against stage3_vt, every old column, value by value; 24 sub-runs (random, seed 6; both kinds + the three special ones)"""
from cm import *; import pandas as pd,numpy as np
S=sorted(os.path.basename(f) for f in glob.glob(VT+'tracks_*.parquet')); S4=sorted(os.path.basename(f) for f in glob.glob(R4+'tracks_*.parquet')); print('same file names',S==S4,len(S)); r=np.random.default_rng(6); L=['tracks_run_139_stat090_0002.parquet','tracks_run_158_stat090_0001.parquet','tracks_run_104_stat090_0016.parquet']+list(r.choice([s for s in S if 'cos' in s],7,replace=False))+list(r.choice([s for s in S if 'cos' not in s],14,replace=False)); D={}
for s in L:
    a=pd.read_parquet(VT+s); b=pd.read_parquet(R4+s); assert len(a)==len(b); miss=[c for c in a if c not in b]; assert not miss,miss
    for c in a:
        x,y=a[c],b[c]; nx,ny=x.isna().to_numpy(),y.isna().to_numpy()
        if x.dtype.kind in 'fc' and y.dtype.kind in 'fc': d=(nx!=ny)|(~nx&~ny&(x.to_numpy()!=y.to_numpy()))
        else: d=(nx!=ny)|(~nx&~ny&(x.astype(str).to_numpy()!=y.astype(str).to_numpy()) if str(x.dtype)==str(y.dtype) or x.dtype==object or str(x.dtype)=='category' else (nx!=ny)|np.r_[pd.to_numeric(x,errors='coerce').to_numpy(float,na_value=-9)!=pd.to_numeric(y,errors='coerce').to_numpy(float,na_value=-9)])
        if d.any(): D.setdefault(c,[]).append((s[7:-8],int(d.sum()),int(d[a.arm.astype(str).to_numpy()!='B'].sum())))
for c,v in D.items(): print(c,'sub-runs',len(v),'rows',sum(q[1] for q in v),'not B',sum(q[2] for q in v),v[:2])
