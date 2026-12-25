"""need.py -- areal mass of an absorber sheet at the counters that would give the missing 243 triggers per pulse -> need.csv.
captures = I (1 - exp(-phi A n sigma t / I)); phi = 1/v-equivalent fluence (budget.csv, room), A = sheet area, I = 3.1e5 thermal neutrons that cross the four wall planes (6.13e5 scattered out x solid angle 0.50; no return).
efficiency per capture: src_table.csv (Geant4 cascades); for Al 0.32 hard gammas per capture (PGAA table in X17PrimaryGenerator.cc) x gline_table.csv, for the others the Geant4 value."""
import numpy as np,pandas as pd
S=pd.read_csv('src_table.csv').set_index('source'); B=pd.read_csv('budget.csv').set_index('sample').loc['room']; I=.50*B.scattered_out; fw,fp=B.fluence_wall,B.fluence_plastic; NA=6.022e23; O=[]
sg=dict(pvc=(33.5,62.5,'black PVC tape 0.2 mm',.027),steel=(3.0,55.,'none known; screws, no sheet',.0),cu=(3.78,63.5,'SiPM boards at the bar ends only',.0),cd=(2520,112.4,'none known',.0),gd=(48800,157.25,'none known',.0),al=(.231,26.98,'2 mm outer plate, already in Geant4',.54))
for k,r in S.iterrows():
    pl,m=k.split('_') if not k.startswith('al') else ('back','al')
    if k.startswith('al') and k!='al_out': continue
    s,A,real,mr=sg[m]; area={'front':1e4,'back':1e4,'board':4*38.**2,'wrap':8*1400.}[pl]; phi={'front':fw,'back':fw,'board':fw*(31.7/25.1)**2,'wrap':fp}[pl]
    N=243/r.per_capture; dN=N*r.err/r.per_capture; x=np.inf if N>=I else -np.log(1-N/I)*I/(phi*area); g=x*A/(NA*s*1e-24)
    realc=I*(1-np.exp(-phi*area*mr/A*NA*s*1e-24/I)); O.append(dict(place=pl,material=m,per_capture=r.per_capture,err=r.err,captures_needed=N,e_captures=dN,share_of_scattered=N/B.scattered_out,g_cm2_needed=g,realistic=real,realistic_g_cm2=mr,triggers_at_realistic=realc*r.per_capture,w16=r.w16,cross=r.cross,trk=r.trk,inward=r.inw))
O=pd.DataFrame(O); O.to_csv('need.csv',index=False); print(O.to_string(float_format=lambda v:f'{v:.3g}'))
b=pd.read_csv('budget.csv').set_index('sample'); print('fluence relative to 3He:',(b.fluence_wall/b.fluence_wall['room']).round(3).to_dict(), (b.fluence_plastic/b.fluence_plastic['room']).round(3).to_dict())
