"""mk_rest.py -- src/S2_rest.npy = beamsim's S2_outside + the direct particles of S2_full with r >= 1.42 cm (gone through the collimator edge without an interaction), which are in neither S2_beam (black apertures, max r 1.42) nor S2_outside (flag inbeam)."""
import numpy as np,pandas as pd; W='/media/ucla/work/ntof_pass2/holistic3/'
o=np.load(W+'beamsim/source/S2_outside.npy'); q=pd.read_parquet(W+'beamsim/source/S2_full.parquet'); q=q[q.inbeam&(np.hypot(q.x,q.y)>=1.42)]
e=np.zeros(len(q),o.dtype); 
for a in o.dtype.names: e[a]=q[a].to_numpy()
np.save(W+'room/src/S2_rest.npy',np.concatenate([o,e])); n=e['pdg']==2112
for a,b in((1e-9,1e-1),(1e-1,10),(10,100),(100,2000)): k=n&(e['E']>=a)&(e['E']<b); print(f'edge n {a}-{b} MeV: records {k.sum()} w {e["w"][k].sum():.3g} +- {(e["w"][k]**2).sum()**.5:.2g}')
g=e['pdg']==22; print('edge photons',g.sum(),'%.3g'%e['w'][g].sum(),'others',(~n&~g).sum())
