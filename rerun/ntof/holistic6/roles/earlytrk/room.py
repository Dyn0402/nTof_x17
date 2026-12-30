"""room.py -- captures in the capsule's aluminium per 7e12 p in the 3He room runs (holistic5/chain tally; 8 time bins per decade) -> room_cap.csv"""
import pandas as pd,numpy as np
t=pd.read_parquet('../../holistic5/chain/tal_nph.parquet'); q=t[(t.kind==1)&(t.name=='He3Cap_Al')&(t.Z==13)].groupby('tb')[['n','nw','nw2']].sum(); q['lo']=10**((q.index-25)/8); q['hi']=10**((q.index-24)/8); q['e']=q.nw2**.5; q=q[(q.lo>.9)&(q.lo<40)]; q.to_csv('room_cap.csv'); print(q.round(2).to_string())
