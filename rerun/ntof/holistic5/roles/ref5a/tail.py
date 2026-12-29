import pandas as pd,numpy as np
d=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic4/hallfe/tal.parquet'); d=d[d.kind==1]; s=d[(d.tag=='setup')]; bs=s[s.name.str.startswith('BackScint')&(s.Z==1)]
for n,q in(('bars H',bs),('set-up',s),('room',d[(d.tag!='setup')&(d.tag!='dump')])): print(n); print(q.pivot_table(index='per',columns='tb',values='w',aggfunc='sum').loc[:,24:48].round(1).to_string())
