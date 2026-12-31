"""a1.py -- 26mAl, 26gAl made in the aluminium of the capsule per 7e12 p from flux x aluminium in the beam x measured/evaluated cross sections (no Geant4 physics)"""
import numpy as np,json,glob
from ear2_beam import beam,flux
S=beam._tables.__wrapped__
import pandas as pd
sm=pd.read_csv(beam.OUT/'summary_july2021.csv'); print('bands',sm.band.unique(),sorted(sm.L.unique())[:12]); 
rng=np.random.default_rng(1)
# geometry (pub capsule), read from DetectorConstruction.cc: outer 11.3/10.6, bore 1.08
zA=np.array([-35,-34,-33,-31,-29,-27,-25,-23,-21,-20,-15,-5,5,15,20,21,23,25,27,29,31,33,35,37,39,40,45,50,51.]); rA=np.array([0,3.803,5.287,7.206,8.48,9.375,9.994,10.386,10.6,10.6,10.6,10.6,10.6,10.6,10.6,10.6,10.386,9.994,9.375,8.48,7.206,5.747,4.708,4.015,3.621,3.5,3.5,3.5,3.5])*11.3/10.6
zG=np.array([-29.5,-28,-26,-24,-22,-20,-15,-5,5,15,20,22,24,26,28,30,32,34,36,38,40,44,50.7]); rG=np.array([.001,6,8,9.165,9.798,10,10,10,10,10,10,9.798,9.165,8,6.299,4.842,3.66,2.711,1.967,1.41,1.026,.75,.75])*1.08
n=2_000_000; x,y=rng.uniform(-11.4,11.4,(2,n)); z=rng.uniform(-35,51,n); r=np.hypot(x,y); m=(r<np.interp(z,zA,rA))&~((r<np.interp(z,zG,rG,left=0,right=0)))
V=22.8**2*86*m.mean(); print('Al volume cm3 %.2f mass %.1f g (Geant4 59.1)'%(V/1e3,V/1e3*2.7))
tip=np.array([-12.5018,-69.56,-14.7449]); val=np.array([-17.6819,15.3589,-2.17689]); ax=(val-tip)/86.; e1=np.cross(ax,[0,0,1.]); e1/=np.linalg.norm(e1); e2=np.cross(ax,e1)
P=tip+ax*(z[m]+35)[:,None]+e1*x[m,None]+e2*y[m,None]
bands=[b for b in sm.band.unique()]; arr={}
for b in bands:
    try: X=beam.sample(1_000_000,rng,L=19.65,band=b)
    except Exception as ex: print(b,ex); continue
    cx,cz=beam.to_chamber(X[0],X[1]); cx=cx-6.90; cz=cz-3.81
    H,ex,ez=np.histogram2d(cx,cz,bins=[np.arange(-80,81,1.)]*2); H/=len(cx)       # per mm2
    i=np.clip(((P[:,0]+80)).astype(int),0,159); k=np.clip((P[:,2]+80).astype(int),0,159); arr[b]=H[i,k].mean()*V*1e2/1e3*2.70/26.98*.6022   # atoms/barn seen by the average beam neutron: density[/mm2]*V[cm3]*100[mm2/cm2]
    print(f'band {b:10s} Al seen {arr[b]:.4f} atoms/b = {arr[b]*26.98/.6022:.2f} g/cm2 ; beam rms {cx.std():.1f} {cz.std():.1f} mm')
nn,e=flux.per_pulse(); E=np.sqrt(e[1:]*e[:-1])/1e6
fine=np.exp(np.linspace(np.log(13.5),np.log(900),4000)); c=np.sqrt(fine[1:]*fine[:-1]); N=np.interp(np.log(fine),np.log(e/1e6),np.r_[0,np.cumsum(nn)]); dn=np.diff(N); print('flux 13.5-900 %.3g'%dn.sum())
def rd(f): a=np.array([[float(q) for q in l.split()[:2]] for l in open(f) if l.strip() and l[0]!='#']); return a[:,0],a[:,1]/1000
def rx(f): a=np.array([[float(q) for q in l.split()] for l in open(f) if l.strip() and l[0]!='#']); o=a[:,0].argsort(); return a[o,0],a[o,2]
et,st=rd('ext/r17p013026.tot'); em,sm_=rd('ext/r17p013026.L01'); I=lambda E0,s0,right=None: np.interp(c,E0,s0,left=0,right=right if right is not None else s0[-1])
mt,mm=I(et,st),I(em,sm_)
# measured-based ground state: Wallner to 19, Nakamura 15-34 MeV neutrons; above, proton data (Michel, Schiekel) scaled to Nakamura at 28.5-34
wE,wS=rx('ext/e_Al-26-G_A.Wallner-22864-002-0-2003'); kE,kS=rx('ext/e_Al-26-G_T.Nakamura-22222-002-0-1991'); pE,pS=rx('ext/p_Al-26-G_R.Michel-O0276-013-0-1997'); o=np.r_[np.diff(pE)>0,True]; pE,pS=pE[o],pS[o]
rat=[k/np.interp(E0,pE,pS) for E0,k in zip(kE,kS)]; print('Nakamura n / Michel p at',kE,np.round(rat,2))
for lab,q in (('p x .40',.40),('p x .55',.55),('p x 1',1.)):
    g=np.where(c<kE[0],np.interp(c,wE,wS,left=0),np.where(c<=33.6,np.interp(c,kE,kS),q*np.interp(c,pE,pS))); GS=globals().setdefault('GS',{}); GS[lab]=g
aE,aS=rx('ext/e_Al-26-M_D.M.Arnold-11520-003-0-1965'); mE,mS=rx('ext/e_Al-26-M_G.S.Mani-20921-004-0-1960')
print('isomer share m/(g+m): Arnold',[(float(a),round(float(s/(s+np.interp(a,kE,kS) if a>15.3 else s+np.interp(a,wE,wS))),3)) for a,s in zip(aE,aS)][-5:],'Mani',[(float(a),round(float(s/(s+np.interp(a,kE,kS))),2)) for a,s in zip(mE,mS)][-4:],'TENDL >20',round((mm[c>20]*dn[c>20]).sum()/(mt[c>20]*dn[c>20]).sum(),3))
A0=arr.get('beam',list(arr.values())[0]); out={}
print('per 7e12 p, Al seen of the slow-beam profile %.4f'%A0); att=1.
def pr(l,s): v=(dn*s).sum()*A0; b=[(dn*s)[(c>=a)&(c<b_)].sum()*A0 for a,b_ in((13,20),(20,35),(35,100),(100,900))]; print(f'  {l:44s} {v:6.0f}   13-20,20-35,35-100,100-900 MeV: {np.round(b,0)}   mean sigma {1e3*(dn*s).sum()/dn.sum():.1f} mb'); out[l]=v
pr('TENDL-2017 26Al g+m',mt); pr('TENDL-2017 26mAl',mm)
for k,g in GS.items():
    pr('measured g, '+k,g)
    for sh in (.25,.32,.47): pr(f'   26mAl, share {sh}',g*sh/(1-sh))
for a in('009020','007016','012023'): pr('TENDL-2017 '+a,I(*rd(f'ext/r17p{a}.tot')))
v=I(*rd('ext/r17p009020.tot')); pr('20F, TENDL to 150 MeV then rising to Vonach/Cline p',np.where(c>150,np.interp(c,[150,590,800],[v[np.searchsorted(c,150)],.0039,.0056]),v))
json.dump(out,open('a1.json','w'),indent=1)
