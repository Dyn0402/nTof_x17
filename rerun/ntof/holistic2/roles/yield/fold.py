"""fold.py -- 12B, 8Li, ... per nominal EAR2 pulse on the capsule wrap: cross sections x Ph4 flux x beam profile x posed CFRP.  Every 12B shape is also normalised to the n_TOF EAR1 activation yield (N = 68.5 +- 4.8 with the paper's weighting function). -> fold.csv, geom.csv"""
import numpy as np, uproot, pandas as pd, sys
from digi import cum; from endf6 import T
DATA='/media/dylan/data/x17/ear2_beam/'; FL='/home/dylan/CLionProjects/MX17_Full_Geant/data/Final_evaluated_flux_Phase4_EAR2.root'
v,e=uproot.open(FL)['h_flux_ear2'].to_numpy(); EC=np.sqrt(e[1:]*e[:-1])/1e6; DL=np.log(e[1:]/e[:-1]); K=EC>5
E,F,D=EC[K],v[K],DL[K]                                   # MeV, E dN/dE per 7e12 p, dlnE
A=[12.9676,-33.9199,32.3332,-15.0657,3.36573,-.291966]; W=lambda x:10**sum(a*np.log10(x)**m for m,a in enumerate(A))   # EAR1 weight /MeV/mb, arXiv:1604.05749 Table 1
def shapes():
    z=np.load('xs/digi.npz'); S={k[:-2]:(z[k],z[k[:-2]+'_s']) for k in z.files if k.endswith('_E')}; S={n:S[n] for n in('TALYS-1.6','TENDL-2009b','TENDL-2010','fig1_blue','G4-Binary','G4-Bertini','G4-INCL')}; S['JENDL/HE-2007']=S.pop('fig1_blue')
    t=T('xs/006_C_012.endf'); g=np.geomspace(13.6,150,3000); a,b=t.xs(103); s=np.interp(g,a,b)*(g<20); E5,s5=t.xs(5)
    for za,x,y in t.products(5):
        if za==5012: s=s+np.interp(g,x,y)*np.interp(g,E5,s5)*(g>=20)
    S['ENDF/B-VIII.0']=(g,s)
    b=S['G4-Binary'];c=S['G4-Bertini']; g=np.geomspace(14,9900,4000); S['Binary<30<Bertini']=(g,np.where(g<30,np.interp(g,*b),np.interp(g,*c))); return S
f=lambda s:np.interp(E,s[0],s[1],left=0,right=s[1][-1] if s[0][-1]<900 else 0)
def nEAR1(s): g=np.geomspace(13.6,1e4,40001); y=np.interp(g,s[0],s[1],left=0,right=s[1][-1]); return np.trapezoid(W(g)*y*g,np.log(g))
if __name__=='__main__':
    rows=[]
    for n,s in shapes().items():
        y=f(s); I2=(F*y*D).sum(); I=cum(*s,hi=1e4); N1=nEAR1(s); c=np.cumsum(F*y*D)/I2; rows.append(dict(shape=n,I_mb=I,N_EAR1=N1,fold_mb_n=I2,flux_eff=I2/I,fold_scaled_to_EAR1=I2*68.5/N1,E50=np.interp(.5,c,E),E16=np.interp(.16,c,E),E84=np.interp(.84,c,E),sig_avg_14_100=I2/(F*D)[(E>13.6)&(E<100)].sum()))
    R=pd.DataFrame(rows); print(R.round(3).to_string()); R.to_csv('fold.csv',index=False); print('neutrons 13.6-100',(F*D)[(E>13.6)&(E<100)].sum(),'13.6-200',(F*D)[(E>13.6)&(E<200)].sum(),'10-100',(F*D)[(E>10)&(E<100)].sum(),'100-200',(F*D)[(E>100)&(E<200)].sum())
