"""height.py -- width and centre of the slow and the fast beam (n_TOF frame, mm about the pipe axis) against height above the target, own call of ear2_beam's transport with the phase-4 source file -> height.csv. Fast weighted with the 12B-like window 14-100 MeV and the flux file / dump ratio left out."""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ear2_beam import optical_transport as O
d=np.fromfile('/media/ucla/work/ntof_pass2/holistic3/flight/ps/EAR2.bin',O.DT); d=d[d['ij']==8]; rng=np.random.default_rng(4); R=[]
for n,lo,hi in (('slow',1.6e-11,1.6e-10),('fast',.014,.1)):
    s=d[(d['E']>lo)&(d['E']<hi)]; s=s if len(s)<30000 else s[rng.choice(len(s),30000,replace=False)]
    for L in (19.3,19.45,19.62,19.65): q=O.transport(s,O.COLLIMATION['july2021'],L,300,rng); z=O.summarise(q); R.append(dict(band=n,L=L,**{k:z[k] for k in ('n_rays','cx_mm','cz_mm','sx_mm','sz_mm','r50_mm','r90_mm')}))
R=pd.DataFrame(R); R.to_csv('height.csv',index=False); print(R.round(2).to_string())
