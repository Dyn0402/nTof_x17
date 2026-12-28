"""mech.py: beam estimate of the plate held at one corner (washer) with the disc on it: sag at the far corner, and force/bend radius to break it by hand -> mech.csv
two webs of 8 mm beside the opening carry everything; clamp to disc centre 35 mm (43 mm minus washer radius), clamp to far corner 78 mm. Material values: typical handbook, ASSUMED."""
import numpy as np,pandas as pd
W=(18.1+1.)*9.81e-3; a,L,b=35.,78.,16.; R=[]
for lam,E,S in(('woven, fibres along the bend',55e3,600.),('woven, 45 deg',14e3,200.),('UD, along fibres',125e3,1400.),('UD, across fibres',9e3,60.)):
    for t in(.3,.5,.75,.95,1.15,1.5,2.,3.):
        I=b*t**3/12; R.append(dict(laminate=lam,t=t,sag_mm=W*a*a*(3*L-a)/(6*E*I),M_break_Nmm=S*b*t*t/6,F_hand_N=S*b*t*t/6/40*2,bend_radius_mm=E*t/2/S))
R=pd.DataFrame(R); R.to_csv('mech.csv',index=False); print(R.pivot(index='t',columns='laminate',values='sag_mm').round(2)); print(R.pivot(index='t',columns='laminate',values='F_hand_N').round(1)); print(R.pivot(index='t',columns='laminate',values='bend_radius_mm').round(0))
