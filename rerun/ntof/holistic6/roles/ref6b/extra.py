"""extra.py -- (a) room pose by my own ray trace; (b) p(equal) with bin errors taken from the disagreement of dedicated and parasitic pulses, and for parasitic pulses alone; (c) figure"""
import re,numpy as np,pandas as pd; from scipy.stats import chi2; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
s=open('ray.py').read().split("if __name__")[0]; exec(s); g,Ta=almap(-.02,.111); g,Tr=almap(-.082,.097)
a=mean(Ta,g,15.2-4.3-.4,8.1-1.1+.92,'id',1.063); b=mean(Tr,g,12.2-2.2-.4,5.7-1.2+.92,'id',1.063); print('room pose and beam / captrk: %.3f (earlytrk 1.21, Geant4 room over beam 1.13-1.22)'%(b/a))
E=pd.read_csv('../earlytrk/final.csv'); OF=pd.read_csv('/media/ucla/work/ntof_pass2/holistic4/captrk/offcomp.csv'); T=[]
for lo,hi in zip(E.lo,E.hi): b=OF[(OF.lo<=lo)&(OF.hi>=hi)].iloc[0] if not (OF.lo==lo).any() else OF[OF.lo==lo].iloc[0]; T.append(E.ratio[E.lo==lo].iloc[0]+b.late/b.pred)
T=np.array(T); k=E.lo>=8; print('dedicated - parasitic in % of the counted rate',(100*(E.ded-E.par)/T)[k].round(1).tolist(),'their statistics',(100*E.stat*2/T)[k].round(1).tolist())
def pe(x,f,lab,sc=1.,com=.185):
    x=np.array(x); V=np.diag(E.stat**2*(1 if lab[0]!='p' else 2.5)+(np.array(f)*T)**2)
    for c in ('eff','b12','leak'): V=V+np.outer(E[c],E[c])
    W=V/np.outer(x,x); z=np.log(x/sc); o=np.ones(6); Wi=np.linalg.inv(W); m=(o@Wi@z)/(o@Wi@o); q=(z-m)@Wi@(z-m); c1=z@np.linalg.solve(W+com**2,z); e=np.hypot((o@Wi@o)**-.5,com); print('%-44s mean %.2f +- %.2f p(all 1) %.3f p(equal) %.3f'%(lab,np.exp(m),np.exp(m)*e,chi2.sf(c1,6),chi2.sf(q,5)))
cl=[.015,.015,.015,.012,.009,.009]; tb=[.0143,.0136,.012,.0087,.0071,.0071]
for sc in (1.,1.17): pe(E.ratio,cl,'both, errors from ded/par closure, / %.2f'%sc,sc); pe(E.par,cl,'parasitic, closure, / %.2f'%sc,sc); pe(E.par,tb,'parasitic, table errors, / %.2f'%sc,sc)
f,ax=plt.subplots(figsize=(6.4,5.6)); th=np.linspace(0,2*np.pi,99); ax.plot(-14.7+11.3*np.cos(th),-9.7+11.3*np.sin(th),color='#777'); ax.text(-22,-20,'aluminium of the capsule',fontsize=9,color='#555')
for m,c,l in (('id','#c44','n_TOF axes used as ours (until now)'),('turned','#2a6fbb','n_TOF axes turned into the hall'),('t180','#aaa','turned by 180° more (control)')):
    r=pd.read_csv(f'joint3_{m}.csv').iloc[1]; ax.errorbar(r.slow_x,r.slow_z,r.e_dz,r.e_dx,fmt='o',color=c,capsize=2,label=f'slow beam, {l}: captures × {r.R:.2f}')
r=pd.read_csv('joint3_turned.csv').iloc[1]; ax.plot(r.slow_x+1.76,r.slow_z+3.53,'s',mfc='none',color='#2a6fbb',label='fast beam (seen by the $^{12}$B tracks)'); ax.plot(-4.7,-.2,'*',ms=11,color='k',label='slow beam in the Geant4 sample'); ax.set(xlabel='x towards D (mm)',ylabel='z towards A (mm)',xlim=(-28,8),ylim=(-24,16),aspect='equal'); ax.legend(frameon=False,fontsize=8,loc='upper left'); f.tight_layout(); f.savefig('fig_place.png',dpi=150)
