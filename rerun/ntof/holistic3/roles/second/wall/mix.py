"""mix.py -- room's hard singles (3-7 MeV) by place group -> which library place stands for it"""
import numpy as np,pandas as pd
d=pd.read_parquet('wall/clu2.parquet'); h=d[(d.E>=3)&(d.E<7)&d.cfg.isin(['he','w20'])].copy(); n=h.name.fillna('?').astype(str)
def G(s):
    if s.startswith('Mech_plate_out'): return 'outer plate'
    if s.startswith('Mech_plate_in'): return 'inner frame'
    if s.startswith('Mech_'): return 'other mechanics'
    if any(k in s for k in('He3','Cap','cap','Wrap','Tape_')): return 'capsule'
    if any(k in s for k in('LS','Liq','Plastic','BC','Back')): return 'scintillators'
    return 'chamber+rest'
h['G']=[G(s) for s in n]; h['wh']=h.w*h.hit
g=h.groupby('G').agg(w=('w','sum'),wh=('wh','sum'),n=('w','size'),npair=('hit','sum')); g['P']=g.wh/g.w; g['share']=g.w/g.w.sum(); g['pairshare']=g.wh/g.wh.sum(); print(g.round(3).to_string()); print('P',g.wh.sum()/g.w.sum())
print(h.groupby(['G','name']).agg(w=('w','sum'),wh=('wh','sum'),n=('w','size')).sort_values('w',ascending=False).head(28).round(2).to_string())
