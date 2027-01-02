"""sens.py -- SENSITIVITY ONLY: how the capsule numbers would move if the fast beam were wider or displaced. Straight neutrons, no scattering. Check: half / no distance slow - fast must give the values of the internal PPAC page (on ucla)"""
import geo; from geo import *
h=.5; g=np.arange(-32,32.1,h); GX,GZ=np.meshgrid(g,g,indexing='ij'); he=np.zeros_like(GX); al=np.zeros_like(GX); t=np.zeros_like(GX); Aal=np.zeros_like(GX)
SL=lambda P:dens(GX,GZ,P,T=SLOW)
for y in np.arange(-50,60,.25):
    s,r=sr(GX,y,GZ); ra=np.interp(s,ZA,RA,left=-9,right=-9); i=(r<ra-.5)&(s<21)&(s>-34.5); a=(r<ra)&~i; he+=i*.25; al+=a*.25
    first=(he<1.)                       # 3He (400 bar class) is black: only the aluminium in front of it sees slow neutrons
    Aal+=a*.25*first
share=lambda P:(SL(P)*(1-np.exp(-he/1.))).sum()/SL(P).sum(); cap=lambda P:(SL(P)*Aal).sum()/SL(P).sum()
X,Y,Z=geo._gr; AT=att(X,Y,Z); b12=lambda P,w:(dens(X,Z,P,w)*AT).sum()
def mean(P,w): q=dens(X,Z,P,w)*AT; return np.array([(q*X).sum(),(q*Z).sum()])/q.sum()
from scipy.optimize import fsolve
m0=mean(PF,1.); O=[]
def row(nm,P,w,dd): O.append((nm,w,*P,*(P-dd),b12(P,w)/b12(PF,1.),cap(P-dd)/cap(PS),share(P-dd)/share(PS),share(P-dd)))
row('page',PF,1.,DD); row('half the distance slow-fast',PF,1.,DD/2); row('no distance',PF,1.,0*DD)
for w in(1.05,1.1,1.2):
    row(f'fast beam x {w}, same place',PF,w,DD); P=fsolve(lambda p:mean(p,w)-m0,PF); row(f'fast beam x {w}, place kept by the 12B centre',P,w,DD)
for d in((-2,0),(2,0),(0,-2),(0,2)): row(f'both beams moved by {d} mm',PF+np.array(d),1.,DD)
import pandas as pd
O=pd.DataFrame(O,columns='case width fast_x fast_z slow_x slow_z b12_pred al_pred he_rel he_share'.split()); O['tracks_1.15']=1.15/O.al_pred; O['b12_1.24']=1.24/O.b12_pred; O['he_0.34']=.34*O.he_rel; O.to_csv('sens.csv',index=False); print(O.round(3).to_string())
