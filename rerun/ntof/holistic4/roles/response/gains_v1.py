"""gains.py -- final small-signal gain k [digitiser mV per MeV of light, before compression] per bar and period, with errors.
production: weighted mean of 2.2 MeV step in beam (2 %), 12B tracks (1.5 %), Cs/Y sources (3 % each); 'gamma' variant: gamma lines only with the step at 1.5 % and sources at 4 %.
other periods: ratio to production from rate matching (closure_runs.csv: 224457) or from the 2.2 MeV step (gains_c.csv of ref3, step inverted through the tube law). -> gains.csv"""
from s5 import *; KP=pd.read_csv('kprod.csv').set_index('bar'); TR=pd.read_csv('trk12b.csv').query('half==2').set_index('bar'); GN=pd.read_csv(H3+'gains_c.csv').set_index(['per','bar']).H
import sys; PO=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/escale/tables/plastic.csv').set_index('bar'); cr=pd.read_csv('closure_runs.csv'); cr=cr[cr.w==1.].set_index(['bar','run']); RR=pd.read_csv('scanres.csv'); O=[]
from scipy.optimize import brentq
E=1.95
def step(per,b,V,path): G=GN[per,b]; m=G*PO.k[b]*E/(1+PO.c[b]*G*E); return brentq(lambda k:law(k*E,b,V,path)-m,1,400)
for b in BARS:
    x=np.array([KP['H 1.99'][b],TR.k_trk[b],KP['Cs 0.48'][b],KP['Y 0.70'][b],KP['Y 1.61'][b]]); w=1/np.array([.02,.015,.03,.03,.03])**2; k=np.exp((w*np.log(x)).sum()/w.sum()); s=max(w.sum()**-.5,np.sqrt((w*(np.log(x)-np.log(k))**2).sum()/w.sum()/2.)); wg=1/np.array([.015,9,.04,.04,.04])**2; kg=np.exp((wg*np.log(x)).sum()/wg.sum())
    kp=k*KP.k[b]; rr=cr.gain[b,224457]/cr.gain[b,224570]; h={p:step(p,b,*( (VP[b],'F') if p=='prod' else (1200,'T') if p=='none' else (V57[b],'T'))) for p in('none','B4C','3He','prod')}
    d=RR[(RR.bar==b)&(RR.j<=9)]; lin=lambda r,s_: d[(d.run==r)&(d.step.astype(str)==s_)].set_index('j').x; g12=lin(224466,'1200'); hi=lin(224466,'1600'); nomF=(lin(224489,'nom')/hi).mean(); nomT=(lin(224466,'nom')/hi).mean(); g0=(g12/hi).mean()     # linear gain relative to 1600 V split
    base=kp/cr.gain[b,224570]       # mV/MeV at 1200 V split
    O.append(dict(bar=b,k_prod=kp,e_prod=s,k_gamma=kg*KP.k[b],k_pre_rate=kp*rr,k_pre_stepB4C=kp*h['B4C']/h['prod'],k_pre_step3He=kp*h['3He']/h['prod'],k_none_step=kp*h['none']/h['prod'],k_eqfan=base*nomF/g0,k_nom466=base*nomT/g0,H_abs=h['prod']/kp))
O=pd.DataFrame(O); r=O.k_pre_step3He/O.k_pre_rate; O['k_pre']=O.k_pre_rate; O['step/rate 3He']=r; O['step/rate B4C']=O.k_pre_stepB4C/O.k_pre_rate; O.to_csv('gains.csv',index=False); pd.set_option('display.width',260); print(O.round(3).to_string(index=False)); print(r.mean(),r.std())
