"""column.py -- carbon seen by the fast beam for each pose (same method for all), relative to the pose of 'q6' (627 atoms per pulse). -> column.csv"""
import sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); import numpy as np,pandas as pd
from sept26_prelim_analysis import capsule_b12_fit as F
P=dict(q6=(-12.2,-5.7,-.082,.097,-6.2,-5.7),q8=(-13.9,-6.9,-.046,.108,-5.9,-4.9),q10=(-15.3,-7.5,-.019,.113,-5.3,-4.5),q12=(-16.2,-8.9,-.010,.130,-4.2,-2.9)); c={k:F.source(v[0],-35.,*v[1:4],*v[4:])[3].mean() for k,v in P.items()}
R=pd.DataFrame([dict(cfg=k,rel=v/c['q6'],pred=627*v/c['q6'],pred_mass16=627*1.6*v/c['q6']) for k,v in c.items()]); R.to_csv('column.csv',index=False); print(R.round(3).to_string())
O=pd.read_csv('jointpose.csv'); O['col']=[F.source(r.x_c,-33.,r.z_c,r.ax,r.az,r.bx,r.bz)[3].mean()/c['q6'] for r in O.itertuples()]; print(O.pivot(index='beam_dz',columns='beam_dx',values='col').round(2).to_string())
