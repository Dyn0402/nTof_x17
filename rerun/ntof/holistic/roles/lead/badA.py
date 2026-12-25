"""What chamber A did in tag 260810_04H59_010 (run_162): tracks and all candidates against event number, against the neighbours."""
from sept26_prelim_analysis import pass1_tracks as p; import numpy as np,pandas as pd
d=p.read(['tag','subrun','arm','event_id','gated','q_total','t_since_flash_ns'],runs=['run_162'],arms=['A','C']); d['arm']=d.arm.astype(str); d['ms']=d.t_since_flash_ns/1e6; d['late']=d.ms>25
t=d[d.late].groupby(['tag','arm']).agg(rows=('gated','size'),gated=('gated','sum'),q=('q_total','median')).unstack(); print(t.tail(12).to_string())
x=d[d.late&(d.tag=='260810_04H59_010')]; e=np.linspace(x.event_id.min(),x.event_id.max()+1,16)
for a in 'AC': y=x[(x.arm==a)]; print(a,'rows',np.histogram(y.event_id,e)[0],'gated',np.histogram(y.event_id[y.gated.fillna(False)],e)[0],'subrun',y.subrun.unique())
