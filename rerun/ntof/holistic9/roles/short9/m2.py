"""m2.py -- 28Al (and short part) as a non-negative mixture of places: walls, bars, wall&bar, height. Prior: Geant4 amounts per place with a free common width"""
from tm import *; from scipy.optimize import nnls
import pandas as pd
T={k:(v[0][:41],v[1][:41],v[2]) for k,v in load().items() if 'fast' not in k}; y,e=data('8',2); e=np.hypot(e,.04*np.abs(y)); g=pd.read_csv('al28_vol.csv').set_index('name'); G4={'al_cap':['He3Cap_Al'],'al_coil':['h3_coil'],'al_plate':['SupportPlate_Al'],'al_frame':['GasFrame_Al'],'al_wfl':['WindowFlange_Al'],'al_hold':[n for n in g.index if 'hold_u' in n],'al_post':[n for n in g.index if 'Mech_post' in n],'al_mpl':[n for n in g.index if 'Mech_plate_in' in n],'al_far':None}
used=sum([v for v in G4.values() if v],[]); rest=g[~g.index.isin(used)]
K=[k for k in G4 if k in T]; n0=[]
for k in K:
    h=T[k][0]; 
    if G4[k]: n0.append(g.loc[G4[k],'dec'].sum())
    else: n0.append(rest.b1.sum()/h[SL['b']][2:6].sum())      # far aluminium: normalised to the bar pulses of Geant4
n0=np.array(n0); A=np.array([T[k][0]*n for k,n in zip(K,n0)]).T; s=np.r_[np.r_[SL['w']],np.r_[SL['b']],np.r_[SL['y']]]; f0=A.sum(1)
print('Geant4 as it is: walls .5-1.2 %.0f (dec table %.0f), bars 1-3 %.0f (%.0f); chi2 w %.0f b %.0f y %.0f'%(f0[SL['w']][3:7].sum(),g.w5.sum(),f0[SL['b']][2:6].sum(),g.b1.sum(),*[(((y-f0)/e)[SL[p]]**2).sum() for p in 'wby']))
for sg in(.3,.6,1.5,None):
    M_=A[s]/e[s,None]; Y=y[s]/e[s]
    if sg: M_=np.r_[M_,np.eye(len(K))/sg]; Y=np.r_[Y,np.ones(len(K))/sg]
    x,_=nnls(M_,Y); f=A@x; w=f[SL['w']][3:7].sum(); b=f[SL['b']][2:6].sum(); print('prior width',sg,dict(zip(K,x.round(2))),'| chi2 w %.0f b %.0f y %.0f'%tuple((((y-f)/e)[SL[p]]**2).sum() for p in 'wby'),'walls %.0f bars %.0f'%(w,b))
i=[K.index(k) for k in('al_coil','al_plate','al_wfl','al_mpl') if k in K]; j=[q for q in range(len(K)) if q not in i]; B2=np.c_[A[:,i].sum(1),A[:,j].sum(1)]; x,_=nnls(B2[s]/e[s,None],y[s]/e[s]); Ci=np.linalg.inv((B2[s]/e[s,None]).T@(B2[s]/e[s,None])); f=B2@x; print('two places (faces, elsewhere)',x.round(2),'+-',np.sqrt(np.diag(Ci)).round(2),'chi2 w %.0f b %.0f y %.0f'%tuple((((y-f)/e)[SL[p]]**2).sum() for p in 'wby'))
x,_=nnls((f0[s]/e[s])[:,None],y[s]/e[s]); f=f0*x; print('one factor',x.round(2),'chi2 w %.0f b %.0f y %.0f'%tuple((((y-f)/e)[SL[p]]**2).sum() for p in 'wby'))
