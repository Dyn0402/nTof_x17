"""make_s2beam.py -- the collimated beam at the plane L = 1847 cm with full statistics: S1_ap carried in straight lines through the black apertures of the second collimator (interactions there are < 0.3 % inside r < 22 mm). -> source/S2_beam.npy; and S2 without the beam -> source/S2_outside.npy"""
import numpy as np,json; W='/media/ucla/work/ntof_pass2/holistic3/beamsim/'; s=np.load(W+'source/S1_ap.npy'); ok=np.ones(len(s),bool); from flux_compare import C4
for _a,_b,D,R in C4[2:]: k=(D*100-s['h'])/s['uz']; ok&=np.hypot(s['x']+k*s['ux'],s['y']+k*s['uy'])<=R
s=s[ok]; k=(1847.-s['h'])/s['uz']; m=np.where(s['pdg']==2112,939.565,0.); g=s['E'].astype(float)/939.565; be=np.where(m>0,np.sqrt(g*(g+2))/(1+g),1.); s['x']+=k*s['ux']; s['y']+=k*s['uy']; s['h']=1847.; s['t']+=k/be/29.9792458; np.save(W+'source/S2_beam.npy',s)
import pandas as pd; Q=pd.read_parquet(W+'source/S2_full.parquet'); Q=Q[~Q.inbeam]; o=np.zeros(len(Q),s.dtype)
for a in s.dtype.names: o[a]=Q[a].to_numpy()
np.save(W+'source/S2_outside.npy',o); n=s['pdg']==2112; print('beam records',len(s),'neutrons',s['w'][n].sum(),'photons',s['w'][~n].sum(),'max r',np.hypot(s['x'],s['y']).max(),'outside records',len(o),'sum',o['w'].sum())
