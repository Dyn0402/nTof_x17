"""al24na.py -- candidate 1: atoms per nominal pulse of 24Na and 27Mg in the capsule aluminium (in the beam), and their singles 60 min after the last pulse, against the measured slow activity. -> al24na.csv
Sigma: ENDF/B-VIII.0 (to 20 MeV; above: constant = upper case, zero = lower case). Al column in the beam: ASSUMED 3 mm (two end domes and liner; 1-6). Index from the recorded pulse list."""
import sys,glob,numpy as np,pandas as pd; Y='/media/ucla/work/ntof_pass2/holistic2/yield/'; sys.path.insert(0,Y)
from endf6 import T; from ear2_beam import flux
n,e=flux.per_pulse(); c=np.sqrt(np.maximum(e[1:]*e[:-1],1e-30))/1e6; t=T('xs/013_Al_027.endf'); print(sorted(k for k in t.S if k[0]==3)[:60]); NAl=.0603*.3*1e-3; at={}
for mt,nm in((107,'24Na'),(103,'27Mg'),(102,'28Al')):
    E,s=t.xs(mt); lo=(np.interp(c,E,s,left=0,right=0)*n).sum()*NAl; k=c<20; y=np.interp(c,E,s,left=0,right=s[-1]); up=(y*n)[c<100].sum()*NAl; q=np.cumsum((np.interp(c,E,s,left=0,right=0)*n)); at[nm]=(lo,up); print(nm,'sigma at 14 MeV',np.interp(14,E,s).round(1),'mb; atoms/pulse %.1f (<20 MeV) ... %.1f (flat to 100 MeV); median E %.1f MeV'%(lo,up,np.interp(.5,q/q[-1],c)))
L='/media/ucla/work/ntof_pass2/holistic2/lifetime/sing/'; tt=[];qq=[]
for f in glob.glob(L+'pulses_*.npz'): z=np.load(f); k=z['t']>1e6; tt.append(z['t'][k]); qq.append(z['q'][k])
tt=np.concatenate(tt); qq=np.concatenate(qq); print('days covered',(tt.max()-tt.min())/86400,'nominal pulses',qq.sum())
for lab,run in(('29 July',224606),('6 Aug',224676)):
    last=np.load(L+f'pulses_{run}.npz')['t'].max(); k=tt<=last+1
    for nm,T12 in(('24Na',898.),('27Mg',9.44)):
        ta=T12*60/np.log(2); I=(qq[k]*np.exp(-(last+3600-tt[k])/ta)).sum()/ta; print(lab,nm,'decays/s at 60 min per atom made per pulse %.4f'%I,'-> Bq from the capsule Al %.1f ... %.1f'%(at[nm][0]*I,at[nm][1]*I))
