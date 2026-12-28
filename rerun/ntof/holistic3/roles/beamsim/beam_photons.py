"""beam_photons.py -- photons in the beam at 19.5 m by energy and arrival time, per 7e12 p (n_TOF FLUKA dump, optical through the capture collimator), and what they scatter off the capsule into the arms. -> beam_photons.csv"""
import sys,glob; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); import numpy as np,pandas as pd; from ear2_beam.optical_transport import DT; from flux_compare import C4
fs=sorted(glob.glob('/media/ucla/work/nTof_x17/gamma_flash/fluka/ph4/*EAR2.bin')); d=np.concatenate([(lambda x:x[x['ij']==7])(np.fromfile(f,DT)) for f in fs]); rng=np.random.default_rng(1); px=d['x']+10.8; pz=d['z']-9.86; py=d['y']/100; L0=18.132; n=100; ok=np.ones((len(d),n),bool)
r=1.09*np.sqrt(rng.random((len(d),n))); a=2*np.pi*rng.random((len(d),n)); qx,qz=r*np.cos(a),r*np.sin(a)
for cx,cz,D,R in C4[:-1]: f=((D-py)/(L0-py))[:,None]; ok&=np.hypot(px[:,None]*(1-f)+f*qx,pz[:,None]*(1-f)+f*qz)<=R
w=d['w']*ok.mean(1)*np.pi*.0109**2/(L0-py)**2/(2*np.pi*(1-.9961947))*7e12/(len(fs)*1e5); E=d['E']*1e3; t=d['t']*1e6      # us after the photons of the flash (all photons fly alike)
eb=[.1,.3,.6,1,1.75,3,7,10,30,100,1e5]; tb=[0,.05,1,10,100,300,1000,2000,3000,5000,12000,1e9]; H=np.histogram2d(E,t,[eb,tb],weights=w)[0]; N=np.histogram2d(E,t,[eb,tb])[0]
T=pd.DataFrame(H,index=[f'{x}-{y} MeV' for x,y in zip(eb[:-1],eb[1:])],columns=[f'{x}-{y} us' for x,y in zip(tb[:-1],tb[1:])]); T.loc['sum']=T.sum(); T['sum']=T.sum(axis=1); T.to_csv('beam_photons.csv'); print(T.map(lambda v:f'{v:.2g}').to_string()); print('records later than 1 ms',N[:,6:].sum())
m=t>1000; ee=E[m]; ww=w[m]   # Compton at 60-120 deg on 2 g/cm2
k=ee/.511
for lab,x in(('2 g/cm2 of capsule',2.),):
    c=np.linspace(-.7,.7,57); tot=np.zeros(6); eb2=[.05,.3,.6,1,1.75,3,99]
    for ci in c: ep=ee/(1+k*(1-ci)); kn=.5*(2.818e-13)**2*(ep/ee)**2*(ep/ee+ee/ep-(1-ci**2)); tot+=np.histogram(ep,eb2,weights=ww*kn*2*np.pi*(c[1]-c[0])*6.022e23*.5*x)[0]
    print('photons later than 1 ms scattered into the four arms (45-135 deg),',lab,dict(zip(['.05-.3','.3-.6','.6-1','1-1.75','1.75-3','>3'],tot.round(1))))
print('13C(g,p)12B: photons above 17.5 MeV per pulse',w[E>17.5].sum(),' 12C(g,X): no 12B possible')
