"""ntrig.py -- 12B triggers per 7e12 protons at time zero from the recorded DREAM triggers (stage3_r4 trigger list, dead time corrected), independent of the n_TOF pulse sample of yield. -> ntrig.csv"""
import numpy as np,pandas as pd
from sept26_prelim_analysis import pass1_tracks as P1
E=np.array([30.,35,40,45,50,55,60,65,70,74]); D=P1.denominators(E,runs=[f'run_{i}' for i in range(84,163)]); print(D.round(3).to_string()); D.to_csv('ntrig_den.csv',index=False)
p=D.protons.iloc[0]/7e12 if D.protons.iloc[0]>1e10 else D.protons.iloc[0]; print('nominal pulses',p,'pulses',D.pulses.iloc[0]); w=np.diff(E); y=D.n_true.to_numpy(); e=np.sqrt(D.n_recorded.to_numpy())/D.w_live.to_numpy(); tau=29.142
for cos,li in((23.46,0.),(23.46,11.5),(23.46,14.)):
    b=(cos*D.pulses.iloc[0]+li*p)*w*1e-3; f=np.exp(-E[:-1]/tau)-np.exp(-E[1:]/tau); N=(y-b)/f/p; s=e/f/p; k=E[:-1]>=40; print('cosmics Hz',cos,'8Li Hz per 7e12',li,'per bin',N.round(1),'+-',s.round(1),'| 40-74 ms',np.average(N[k],weights=1/s[k]**2).round(2))
