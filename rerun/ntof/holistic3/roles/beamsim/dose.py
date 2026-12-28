"""dose.py -- external test of the simulated field outside the beam: ambient dose H*(10) per 7e12 p from station_<tag>.csv, against n_TOF's LUPIN values (4-30 nSv per pulse, far to near; board, beamdoc 15:20).
Coefficients: ICRP-74 type neutron H*(10)/fluence, typed from memory (assumed, +-15 %); positions of the LUPIN are not known to us. -> dose.csv"""
import numpy as np,pandas as pd,sys
c={'1e-3..1e-2':8,'1e-2..1e-1':45,'1e-1..1e0':270,'1e0..1e1':430,'1e1..1e2':450,'1e2..1e3':350}; rows=[]
for tag in('ours_shielding','ntof_shielding','nopipe_shielding'):
    R=pd.read_csv(f'station_{tag}.csv'); R=R[R.sp=='n']
    for a,b in((50,500),(500,1500)):
        A=np.pi*(b*b-a*a)/100; q={k:R[R.E_MeV==k][f'r{a}-{b}'].sum()/A for k in c}; d={k:q[k]*c[k]/1e3 for k in c}; rows.append(dict(config=tag,r_mm=f'{a}-{b}',flu_cm2=sum(q.values()),flu_gt10MeV=q['1e1..1e2']+q['1e2..1e3'],dose_nSv=sum(d.values()),share_gt10MeV=(d['1e1..1e2']+d['1e2..1e3'])/sum(d.values())))
D=pd.DataFrame(rows); D.to_csv('dose.csv',index=False); print(D.to_string())
