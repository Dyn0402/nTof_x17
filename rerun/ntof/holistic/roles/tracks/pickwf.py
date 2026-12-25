import numpy as np,pandas as pd
rows=[]
def add(d,arm,cls,n=4,seed=0):
    d=d.sample(min(n,len(d)),random_state=seed); rows.append(d[['tag','ev']].assign(arm=arm,cls=cls))
T='260731_16H02_003'
an=pd.read_parquet('cache/anom_A.parquet'); q=an[an.tag==T]; rows.append(q[['tag','ev']].assign(arm='A',cls='anom'+q.cl.astype(str)))
D=pd.read_parquet('cache/trk_D.parquet',columns=['tag','ev','ms','x_local','y_local','q_total','wall_D'],filters=[('gated','==',True),('tag','==',T)])
add(D[(D.ms>26)&(D.x_local-106).abs().lt(12)&(D.y_local+13).abs().lt(12)],'D','island106'); add(D[(D.ms>26)&(D.x_local+85).abs().lt(20)&(D.y_local+49).abs().lt(20)],'D','spot-85'); add(D[D.ms.between(14,24)&~D.wall_D.astype(bool)],'D','junk',6); add(D[(D.ms>26)&(D.x_local.between(0,80))&(D.y_local>30)],'D','normal',2)
U='260730_07H28_001'; an=pd.read_parquet('cache/anom_C.parquet'); q=an[an.tag==U]; rows.append(q[['tag','ev']].assign(arm='C',cls='anom'+q.cl.astype(str)))
s=pd.read_parquet('cache/spike.parquet'); s=s[s.columns]; print(s.head(2).T)
R=pd.concat(rows); R.to_csv('wf/events.csv',index=False); print(R.groupby(['tag','arm','cls']).size())
s=s[(s.arm=='A')&s.cosmic&(s.y_w.abs()*1000<.3)]; V=s.tag.value_counts().index[0]; print(V,(s.tag==V).sum()); add(s[s.tag==V].rename(columns={'event_id':'ev'}),'A','spike_w0',6)
R=pd.concat(rows); R.to_csv('wf/events.csv',index=False); print(R.tag.unique())
