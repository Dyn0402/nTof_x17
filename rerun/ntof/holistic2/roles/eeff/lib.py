import glob,os,numpy as np,pandas as pd,pyarrow.parquet as pq
SRC=(-10.9,-4.5)
SUBS=sorted(os.path.basename(f)[:-8] for f in glob.glob('cache/k/*.parquet'))
RUN={s:int(s.split('_')[1]) for s in SUBS}
SI={s:i for i,s in enumerate(SUBS)}
def odd(s): return SI[s]%2==1            # halves: sub-runs alternate, so both halves hold every run and target
def trk(cols=None,arm=None,subs=None,filters=None):
    L=[]
    for s in (subs or SUBS):
        f=list(filters or [])+([('arm','=',arm)] if arm else [])
        d=pq.read_table(f'cache/k/{s}.parquet',columns=cols,filters=f or None).to_pandas(); d['si']=np.int16(SI[s]); L.append(d)
    return pd.concat(L,ignore_index=True)
def trg(cols=None,subs=None,filters=None):
    L=[]
    for s in (subs or SUBS): d=pq.read_table(f'cache/t/{s}.parquet',columns=cols,filters=filters).to_pandas(); d['si']=np.int16(SI[s]); L.append(d)
    return pd.concat(L,ignore_index=True)
E2=np.r_[np.arange(1,26,1.),30.,40,50,76]
