"""Geant4: lepton multiplicity over arms, same selection as pair_fold (>=20 mm gap, |tan|<0.5 true)."""
import sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import numpy as np, pandas as pd, json
from pathlib import Path
from sept26_prelim_analysis import same_chamber_g4 as G
OUT=Path('/media/ucla/work/ntof_pass2/pair5/team/control')
L,C=G.load(Path('/media/ucla/work/ntof_pass2/g4_sim/same_arm/parts'))
print({k:v for k,v in C.items() if 'trig' in k or k.startswith('N')})
rows=[]
for arm in range(4):
    R,t,res=G.frame(L,arm); g=L[(L.arm==arm)&((L.w_max-L.w_min)>=20)].copy()
    d=np.c_[g.px0,g.py0,g.pz0]@R.T; g['tu'],g['tv']=d[:,0]/d[:,2],d[:,1]/d[:,2]; g['dw']=np.sign(d[:,2])
    print(arm,len(g),res); rows.append(g)
T=pd.concat(rows); T['armL']=T.arm.map({0:'D',1:'B',2:'A',3:'C'}); T.to_parquet(OUT/'g4_tracklike.parquet')
json.dump(C,open(OUT/'g4_counts.json','w'))
