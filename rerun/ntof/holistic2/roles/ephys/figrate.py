"""figrate.py -- fig_rate.png: dedicated / parasitic ratio of the corrected capsule tracks per proton, and before the channel correction; time and neutron energy"""
from lib import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.read_csv('origin.csv'); fg,ax=plt.subplots(1,2,figsize=(11,4.4),sharey=True); t2e=lambda t:1e3*5.2270e-9*(19.5/(np.maximum(t,1e-3)*1e-3))**2; e2t=lambda e:19.5/np.sqrt(np.maximum(e,1e-6)*1e-3/5.2270e-9)*1e3
for x,a in zip(ax,'AC'):
    P=R[(R.arm==a)&(R.c=='capsule')&(R.hi<=30)&(R.lo>=2)].pivot(index='lo',columns='cls',values=['rate','err','acc']); r=P.rate.ded/P.rate.par; e=r*np.hypot(P.err.ded/P.rate.ded,P.err.par/P.rate.par); raw=r*P['acc'].ded/P['acc'].par; m=P.index+.5
    x.axhspan(.95,1.05,color='#dddddd',lw=0); x.plot(m,raw,'s',mfc='none',ms=4,color='#8c6bb1',label='no correction for blocked channels'); x.errorbar(m,r,e,fmt='o',ms=4,color='k',lw=.8,label='corrected'); x.set(xscale='log',ylim=(0,1.3),xlim=(2,30),xlabel='time since the γ flash [ms]',title=f'chamber {a}',xticks=[2,3,5,8,12,20,30]); x.set_xticklabels([2,3,5,8,12,20,30]); x.minorticks_off(); x.grid(alpha=.25)
    s=x.secondary_xaxis(.9,functions=(t2e,e2t)); s.set_xticks([10,30,100,300]); s.set_xticklabels(['10','30','100','300'],fontsize=7); s.set_xlabel('neutron energy [meV]',fontsize=7.5); s.minorticks_off()
ax[0].set_ylabel('dedicated / parasitic, tracks per proton'); ax[1].legend(frameon=False,loc='lower right',fontsize=8.5); fg.tight_layout(); fg.savefig('fig_rate.png',dpi=150)
