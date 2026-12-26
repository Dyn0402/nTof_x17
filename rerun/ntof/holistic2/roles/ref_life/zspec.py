"""zspec.py -- energy spectrum of the short activity in windows without protons (regression on i8 per energy bin) and from the pulse-to-pulse regression, against Geant4 8Li, 12B, and the capture spectrum of 12-20 ms; decays per pulse"""
from zero import *; import regr
z=np.load('sim.npz'); ED=z['ED']; l8=z['8Li'][0]
G=np.array([2.5,3.3,4.5,5.7,7.5,10.5,13]); pz=[];ez=[]
for a,b_ in zip(G[:-1],G[1:]): p,s,*_=reg((a,b_)); pz.append(p[1]); ez.append(s[1])
pz,ez=np.array(pz),np.array(ez); sh=np.array([l8[(ED[:-1]>=a-1e-6)&(ED[1:]<=b_+1e-6)].sum() for a,b_ in zip(G[:-1],G[1:])])
import et; from base import *
d=et.prep(G,(12,20)); dl=et.prep(G,(45,79)); cap=(d['N'].sum(1)-d['cos']*8); s12=(dl['N'].sum(1)-dl['cos']*34); e=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14); cap=cap-s12*e(12,20)/e(45,79); s12=s12/s12.sum(); cap=cap/cap.sum()
for nm,t in(('8Li Geant4',sh),('12B data 45-79 ms',s12),('captures data 12-20 ms',cap)):
    A=(pz*t/ez**2).sum()/(t*t/ez**2).sum(); eA=(t*t/ez**2).sum()**-.5; c=(((pz-A*t)/ez)**2).sum(); k=(G[:-1]>=3.2)&(G[1:]<=7.6); print(f'{nm:24s} chi2 {c:.1f}/5  rate 3.3-7.5 {A*t[k].sum():.2f}+-{eA*t[k].sum():.2f} Hz per pulse; expected per bin',(A*t).round(2))
print('measured',pz.round(2),'+-',ez.round(2)); e=dict(zip(['2.5-3.3','3.3-4.5','4.5-7.5','8.5-13'],[]))
p8=l8[(ED[:-1]>=3.29)&(ED[1:]<=7.51)].sum()
for a,ea in((11.3,1.3),(9.07,2.5),(12.02,1.48),(16,0)): print(f'A8 {a}: decays per pulse {a*1.21/p8:.0f}+-{ea*1.21/p8:.0f}')
print('A8 from atoms 3.5, 82, 82x1.9:',[round(n*p8/1.21,2) for n in(3.5,82,156)])
# free lifetime of the short activity
w0=W[W.beam&W.q.gt(-1)&(W.ps>1e6)]
