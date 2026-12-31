import pandas as pd,numpy as np
j=pd.read_parquet('cx.parquet'); print([c for c in j if c.endswith('1')]); r=pd.read_parquet('rest3.parquet'); R=pd.read_parquet('mod_all.parquet')
f=(r.doca>40)|(r.vax>100); fm=(R.doca>40)|(R.vax>100); q=j[j.m1<.5]; st=q[(q.m2>.75)]
t=pd.DataFrame(dict(data_far=r[f].groupby('lab').size(),late=r[f&(r.dl>1.5)].groupby('lab').size(),model_far=R[fm].groupby('lab').w.sum() if 'lab' in R else np.nan,steep_late=st[st.dt>1].groupby('lab').n.sum(),steep_early=st[st.dt<-1].groupby('lab').n.sum())); t['leak']=t.late/t.steep_late; t['exc_prompt']=t.data_far-t.late-t.model_far; print(t.round(2)); print(t.sum().round(1).to_dict())
