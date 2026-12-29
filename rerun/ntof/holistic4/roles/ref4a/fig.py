import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); f,ax=plt.subplots(1,3,figsize=(15,4.6)); r=pd.read_csv('raw.csv').groupby(['time','W'])[['h','n']].sum(); r['P']=r.h/r.n; p=pd.read_csv('p1.csv'); p=p[p.t=='42-79']
ax[0].errorbar(p.W,p.P_shift,p.e,fmt='o-',c='#333',label='stored time, 36 sub-runs'); 
for k,c,l in(('raw','#2a6fbb','raw time, no flash time (3 sub-runs)'),('stored','#d9822b','stored time, same 3 sub-runs')): x=r.loc[k]; ax[0].plot(x.index,x.P,'s--',c=c,label=l)
ax[0].set(xscale='log',xlabel='half width of the window [ns]',ylabel='P(wall | plastic 3–9 MeV), late',ylim=(.3,.7)); ax[0].legend(frameon=False,fontsize=9)
c=pd.read_csv('cut.csv'); c=c[(c.arm=='all')&(c.case=='drawn')]
for (n,l),k in zip({'old':'old tables','new':"spec's response",'no12B, old width':'no 12B, old width','no12B, tracks width':'no 12B, width from tracks','no12B, source width a/sqrt(E) b=0':'no 12B, width from sources','own muon curve, tracks width':'own muon curve'}.items(),['#999','#333','#7fb3e6','#2a6fbb','#1b3f73','#d9822b']): x=c[c.resp==n].iloc[0]; ax[1].plot([3.3,4,5,6,7],[x[str(v)] for v in(3.3,'4','5','6','7')],'o-',c=k,label=l)
ax[1].axhline(1,c='#bbb',lw=1); ax[1].set(xlabel='energy cut [MeV]',ylabel='$^{12}$B decays / value at the hardware edge',ylim=(.5,1.3)); ax[1].legend(frameon=False,fontsize=9,loc='lower left')
e=pd.read_csv('early5.csv'); g=e[(e.sat=='mV')&e.lo.between(3,6)&(e.per=='3He')].groupby(['resp','bar'])[['d','m','vd','vm']].sum(); B=[a+b for a in 'ABCD' for b in '12']
for i,(k,cc) in enumerate((('old','#999'),('new','#2a6fbb'))): x=g.loc[k]; y=x.d/x.m; ax[2].errorbar(np.arange(8)+i*.15,y[B],y[B]*np.sqrt(x.vd/x.d**2+x.vm/x.m**2)[B],fmt='o',c=cc,label=k+' response')
ax[2].set_xticks(range(8),B); ax[2].set(ylabel='early 3–7 MeV pulses, data / Geant4 ($^3$He)',ylim=(1.4,3.3)); ax[2].legend(frameon=False); f.tight_layout(); f.savefig('fig_ref4a.png',dpi=130)
