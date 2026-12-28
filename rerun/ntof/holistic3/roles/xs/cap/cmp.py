"""cmp.py -- table: multiplicity, sum energy and energy by window, Geant4 11.4.3 against CapGam and ENDF/B-VIII.0 -> cmp.csv"""
from spectra import *; import pandas as pd
B=[(0,1),(1,2),(2,3),(3,5),(5,8),(8,12)]; R=[]
def row(z,src,h,Q,cov=1.,extra=None): R.append(dict(Z=z,el=SY[z],src=src,mult=h.sum(),sumE=(h*mid).sum(),Q=Q,ratio=(h*mid).sum()/Q,cov=cov,**{f'{a}-{b}':(h*mid)[(mid>a)&(mid<b)].sum() for a,b in B},**(extra or {})))
for z in SY:
    Qt=sum(a*s*q for _,a,s,q in ISO[z])/sum(a*s for _,a,s,q in ISO[z])
    for d,t in (('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/o114','G4 11.4.3'),('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/o112','G4 lxplus')):
        for tag in ([None,'13hp'] if z==13 else [None]):
            if os.path.exists(f'{d}/z{tag or z}.csv'): h,i=g4(d,z,tag); row(z,t+(' own Al' if tag else ''),h,Qt,1.,dict(rms=i['rms']))
    for f,t in ((CG,'CapGam'),(endf_iso,'ENDF8')):
        r=natural(z,f)
        if r: row(z,t,r[0],r[1],r[2])
T=pd.DataFrame(R); T.to_csv(H+'cmp.csv',index=False); print(T.drop(columns='Z').round(2).to_string())
