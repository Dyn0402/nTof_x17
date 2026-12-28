"""lines.py -- strongest lines per 100 captures (natural element): CapGam against Geant4 11.2.1 and 11.4.3 (+-6 keV) -> lines.csv"""
from spectra import *; import pandas as pd; R=[]
for z in SY:
    if z in (1,82): continue
    c=natural(z,CG)[0]; a=g4('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/o112',z)[0] if z!=13 else g4('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/o114',13)[0]; b=g4('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/o114',z)[0]; m=mid>1; v=lambda h,i:100*h[max(i-1,0):i+2].sum(); h=np.where(m,c*mid,0); used=[]
    for i in np.argsort(-h):
        if any(abs(i-u)<4 for u in used): continue
        used.append(i); R.append(dict(el=SY[z],MeV=round(mid[i],2),CapGam=v(c,i),G4_1121=v(a,i),G4_1143=v(b,i)))
        if len(used)==4: break
R=pd.DataFrame(R); R.to_csv(H+'lines.csv',index=False); print(R.round(1).to_string())
