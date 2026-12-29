"""sens2.py -- background and signal input in the X17 opening-angle region (region.csv, frozen from simulation), per pair of arms and slice: toys of model2 -> sens.csv. model3_region.csv = the model run with the region as one exact bin per pair (model2.py look tag=_region (model3) edges=region)."""
import numpy as np,pandas as pd; from lib import PAIRS,OPP; from sept26_prelim_analysis import ipc_channels as IC,ipc_born as IB
R=pd.read_csv('model3_region.csv'); REG=pd.read_csv('region.csv').set_index('pair'); A=pd.read_csv('accept3.csv').set_index(['source','pair']); C=pd.read_csv('ncap.csv').set_index('win'); sg=55e-6/(55e-6+5333); aM=IB.alpha_pair('M1'); aE=.05519/55.; CP=['displaced','cosmic','crossing','b12','al','alpair']; O=[]
from model3 import toys; mm,y=toys(R); fr=np.ones(len(R))
def row(nm,k):
    f=fr*k; q=R[k]; t=(mm*f).sum(1); d=dict(sample=nm,data_region=int(np.round((R.data*f).sum())) if (R.data>=0).all() else -1,background=(R.exp*f).sum(),e_background=t.std(),**{c:(R[c]*f).sum() for c in CP}); s={k2:0. for k2 in ('x17','x17p','m1','e0')}
    for w,p in {(r.win,r.pair) for r in q.itertuples()}:
        n=C.captures_live[w]
        for k2,src,al in (('x17','X17 4.9 ps',1),('x17p','X17 prompt',1),('m1','3He pairs M1',aM),('e0','3He pairs E0',aE)): s[k2]+=n*al*A.in_region[src,p]*1e-3
    d.update(x17_per_unit_BR=s['x17'],x17_prompt_per_unit_BR=s['x17p'],ipc_M1=s['m1'],ipc_E0=s['e0']); return d
for p in PAIRS:
    for w in R.win.unique(): 
        k=((R.pair==p)&(R.win==w)).to_numpy(); 
        if k.any(): O.append(row(f'{p} {w}',k))
for p in PAIRS: O.append(row(f'{p} all',(R.pair==p).to_numpy()))
O.append(row('all pairs',np.ones(len(R),bool))); O=pd.DataFrame(O); O.to_csv('sens3.csv',index=False); pd.set_option('display.width',250); print(O.round(5).to_string())
