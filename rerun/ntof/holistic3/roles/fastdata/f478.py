"""f478.py -- share of the slow beam that the B4C disc absorbs, against neutron energy: 478 keV counts in the walls (0.15-0.30 MeV, B4C - 3He of the week) / (EAR2 flux x Geant4 response per capture) -> f478.csv
Response: role early's Geant4 (every slow neutron absorbed, line 56 % -> 94 %): 1839 counts per wall group above 0.15 MeV for 5.33e6 neutrons -> with 94 % 3090; 0.15-0.30: 1541 x 1.68 = 2589"""
import numpy as np,pandas as pd,sys
from w478 import load,S
from ear2_beam import flux
B,TE,AE=load([224450,224451,224452,224453,224454]); H,_,_=load([224456,224457,224462,224464,224467]); N0,_,_=load([224345,224347,224349,224353])
def band(X,lo,hi):
    t=0
    for a in 'ABCD':
        for g in range(4):
            for e in(1,2):
                h=X[f'H_WAL{a}{2*g+e}']; k=S.W.k[f'{a}{g+1}']/2; c=np.concatenate([np.zeros((len(h),1)),np.cumsum(h,1)],1); f=lambda x:np.array([np.interp(np.log(x*k),np.log(AE),r) for r in c]); t=t+(f(hi)-f(lo))/32
    return t
n,e=flux.per_pulse(); c=np.r_[0,np.cumsum(n)]; tE=lambda t:(19.5/13831.6/(t*1e-3))**2
rows=[]
for i in range(0,len(TE)-3,3):
    t0,t1=TE[i],TE[i+3]
    if t0<.1 or t1>18: continue
    d={k:band(X,.15,.30)[i:i+3].sum() for k,X in(('b',B),('h',H),('n',N0))}; F=np.interp(np.log(tE(t0)),np.log(np.maximum(e,1e-9)),c)-np.interp(np.log(tE(t1)),np.log(np.maximum(e,1e-9)),c)
    if t0>.97: pass
    ev=(tE(t0)*tE(t1))**.5; x=.0055*3840*np.sqrt(.0253/ev); rows.append(dict(t0=t0,t1=t1,E_eV=ev,flux=F,B4C=d['b'],He3=d['h'],none=d['n'],share=(d['b']-d['h'])/(F*2589/5.33e6),share_none=(d['b']-d['n'])/(F*2589/5.33e6),black=1-np.exp(-x)))
R=pd.DataFrame(rows); R.to_csv('f478.csv',index=False); print(R.round(3).to_string())
