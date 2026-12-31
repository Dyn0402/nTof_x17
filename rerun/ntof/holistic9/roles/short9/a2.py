"""a2.py -- 28Al: where must the aluminium sit? Geant4 by place (dec_nph, w5 and b1), scale 'beta places' and the rest to the data; variants of the grouping; toys"""
import pandas as pd,numpy as np
g=pd.read_csv('al28_vol.csv'); rng=np.random.default_rng(1); W,eW,Bb,eB=600.,50.,350.,25.
r=g.w5/g.b1.clip(lower=.1); beta=g.name.str.contains('SupportPlate|h3_coil|WindowFlange_Al|Mech_plate_in'); hold=g.name.str.contains('hold_u'); cap=g.name.eq('He3Cap_Al'); fr=g.name.str.contains('GasFrame|Mech_|BackScint|WindowFlange_Al|SupportPlate|h3_coil|hold_u|He3Cap')
S={'faces (plates, coil, window flange, wall plates)':beta,'faces + hold':beta|hold,'faces + capsule':beta|cap,'all near set-up':fr,'support plates only':g.name.eq('SupportPlate_Al'),'coil only':g.name.eq('h3_coil')}
for k,m in S.items():
    A=np.array([[g.w5[m].sum(),g.w5[~m].sum()],[g.b1[m].sum(),g.b1[~m].sum()]]); D=np.stack([rng.normal(W,eW,20000),rng.normal(Bb,eB,20000)]); x=np.linalg.solve(A,D); tot=lambda s:(s*g.dec[m].sum())
    print(f'{k:50s} walls {A[0].round(0)} bars {A[1].round(0)} | factor there {np.median(x[0]):.2f}+-{x[0].std():.2f}, elsewhere {np.median(x[1]):.2f}+-{x[1].std():.2f} | captures there {g.dec[m].sum():.0f} -> {np.median(x[0])*g.dec[m].sum():.0f}; near set-up now {g.dec[fr].sum():.0f} -> {np.median(x[0])*g.dec[m&fr].sum()+np.median(x[1])*g.dec[fr&~m].sum():.0f}')
